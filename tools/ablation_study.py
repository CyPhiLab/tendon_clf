#!/usr/bin/env python3
"""Ablation of Soft ID-CLF-QP on the set-point sequence.

Each variant removes or changes one ingredient; every other weight stays at the robot's
configuration in robot.py (the values of the controller-parameter table). Metrics are the
per-point ones of tools/sequence_benchmark.py (first hold at each of P1..P4, last SS_WINDOW s).

Usage:
  python tools/ablation_study.py                 # run every robot x variant (parallel), then write the table
  python tools/ablation_study.py --table-only    # rebuild the table from results/ablation/*.json
  python tools/ablation_study.py --robots helix --variants ours full_id
  python tools/ablation_study.py --weights       # each tuned weight off alone -> table_ablation_weights.tex
  python tools/ablation_study.py --errors --table-only   # paper table: SS error per robot -> table_ablation_errors.tex
  python tools/ablation_study.py --counts --table-only   # old paper table: points converged -> table_ablation_counts.tex
  python tools/ablation_study.py --w1-sweep      # task-acceleration weight sweep -> table_ablation_w1.tex
"""

import argparse
import contextlib
import io
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

OUT_DIR = ROOT / 'results' / 'ablation'
TABLE = ROOT / 'tools' / 'hardware_figs' / 'figures' / 'table_ablation.tex'

# name -> (label, robot attribute overrides)
VARIANTS = {
    'ours':       ('Soft ID-CLF-QP (ours)', {}),
    'full_id':    ('Full ID (all rows hard)', {'full_id': True}),
    'soft_unact': (r'Soft unactuated rows ($\lambda_\mathrm{u}=10$)', {'reg_unact': 10.0}),
    'soft_unact_0p1': (r'Soft unactuated rows ($\lambda_\mathrm{u}=0.1$)', {'reg_unact': 0.1}),
    # Paper form: the dropped rows penalized directly, lambda_u ||Mbar_u T qdd + hbar_u||^2.
    'soft_rows_0p1': (r'Soft unactuated rows ($\lambda_\mathrm{u}=0.1$)', {'reg_unact': 0.1, 'unact_penalty_form': 'rows'}),
    'soft_rows_10': (r'Soft unactuated rows ($\lambda_\mathrm{u}=10$)', {'reg_unact': 10.0, 'unact_penalty_form': 'rows'}),
    'soft_rows_1e3': (r'Soft unactuated rows ($\lambda_\mathrm{u}=10^3$)', {'reg_unact': 1e3, 'unact_penalty_form': 'rows'}),
    'beta0':      (r'No kinetic energy in CLF ($\beta=0$)', {'beta': 0.0}),
    'no_slack':   (r'No actuated-row slack ($\lambda_s=0$)', {'act_slack': 0.0}),
    # The CLF row itself removed (robot.use_clf = False). A free CLF slack (reg_dl -> 0) is not the same: on helix9 the
    # row still changed results at reg_dl 1e-6 and 1e-9 (2026-12-18).
    'no_clf':     (r'No CLF constraint', {'use_clf': False}),
    'no_clf_rho0': (r'Free CLF slack ($\rho\to 0$)', {'reg_dl': 1e-9}),
    # Weight-off ablation: each tuned cost weight switched off alone. Hessian weights go to 1e-9
    # rather than exactly 0 so the QP stays strictly convex.
    'no_task':    (r'No task-acceleration cost ($w_1=0$)', {'reg_task_acc': 0.0}),
    'no_qdd':     (r'No acceleration regularization ($w_2\to 0$)', {'reg_qdd': 1e-9}),
    'no_u':       (r'No input regularization ($w_3\to 0$)', {'reg_u': 1e-9}),
    # The paper's robots run with w3 -> 0 (robot.py, 2026-12-19); this restores the earlier tuned w3 (robot.reg_u_tuned:
    # helix9 0.2, MyoHand and SpiRob 1.5).
    'with_u':     (r'With input penalty ($w_3>0$)', {'reg_u_tuned': True}),
}
# The paper's robots. helix9 and myohand run in their demo loops (tools/sequence_demo_robots.py), as they were tuned;
# the earlier tendon (Finger) and helix remain available.
# The paper's MyoHand is the five-fingertip hand (myohand5, 2026-12-23); myohand (index tip only) stays available.
ROBOTS = [('myohand5', 'MyoHand'), ('helix9', 'Helix'), ('spirob_horz', 'SpiRob')]
OTHER_ROBOTS = [('tendon', 'Finger'), ('helix', 'Helix (joint torque)'), ('myohand', 'MyoHand (index tip)')]
DEMO_ROBOTS = ('helix9', 'myohand', 'myohand5')

# Task-acceleration weight sweep: w1 (robot.reg_task_acc) scaled by these factors of the robot's
# tuned value; factor 1 is 'ours'. Variant names are 'w1x<factor>'.
W1_FACTORS = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0]
W1_TABLE = ROOT / 'tools' / 'hardware_figs' / 'figures' / 'table_ablation_w1.tex'
for _f in W1_FACTORS:
    if _f != 1.0:
        VARIANTS[f'w1x{_f:g}'] = (rf'$w_1\times{_f:g}$', {'reg_task_acc_scale': _f})
ABLATION_VARIANTS = ['ours', 'full_id', 'soft_unact', 'beta0', 'no_clf']
WEIGHT_VARIANTS = ['ours', 'no_task', 'no_qdd', 'no_u', 'beta0', 'no_clf']
WEIGHT_TABLE = ROOT / 'tools' / 'hardware_figs' / 'figures' / 'table_ablation_weights.tex'


def w1_variant(f):
    return 'ours' if f == 1.0 else f'w1x{f:g}'


def run_one(robot_name, variant):
    """Simulate one robot x variant in this process and write its JSON record."""
    import mujoco
    import robot as rm
    import utils
    import sequence_benchmark as sb
    from controllers import IDCLFQPController

    overrides = VARIANTS[variant][1]
    used = {}

    class AblationRobot(rm.Robot):
        def _setup_robot_config(self):
            super()._setup_robot_config()
            for k, v in overrides.items():
                if k == 'reg_task_acc_scale':
                    self.reg_task_acc = v * self.reg_task_acc
                elif k == 'reg_u_tuned':
                    self.reg_u = self.reg_u_tuned
                else:
                    setattr(self, k, v)
            used['reg_task_acc'] = float(self.reg_task_acc)

        def initialize_simulation_state(self):
            super().initialize_simulation_state()
            # The control loop otherwise starts with qM uncomputed on robots whose
            # initialization does not call mj_forward (tendon, helix).
            mujoco.mj_forward(self.model, self.data)

    utils.Robot = AblationRobot
    # Let the controller read beta / full_id from the robot, where the overrides live.
    utils.IDCLFQPController = lambda beta=None, full_id=None: IDCLFQPController()

    qp_failures = 0

    class CountFailures(io.StringIO):
        def write(self, s):
            nonlocal qp_failures
            qp_failures += s.count('DAQP')
            return len(s)

    rec = dict(robot=robot_name, variant=variant, overrides=overrides)
    try:
        with contextlib.redirect_stdout(CountFailures()):
            res = utils.simulate_model(headless=True, control_scheme='id_clf_qp',
                                       experiment='sequence', model_name=robot_name)
        t, x, xd, qv = (np.asarray(res[k]) for k in ('sim_time', 'x', 'xd', 'qvel'))
        finite = bool(np.isfinite(x).all() and np.isfinite(qv).all())
        rec.update(sim_time=float(t[-1]), finite=finite, qp_failures=qp_failures)
        rec['reg_task_acc'] = used.get('reg_task_acc')
        if finite:
            m = sb.hold_metrics(dict(t=t, x=x, xd=xd, qd=qv[:, sb.hinge_dofs(robot_name)]))[:4]
            rec['points'] = [dict(err_mm=float(r[0]), qd_mrad=float(1e3 * r[2]), settle_s=float(r[1]),
                                  rate_mm_s=float(1e3 * r[4]), drift_mm_s=float(1e3 * r[5]),
                                  converged=bool(r[0] <= 1e3 * sb.CONV_ERR and r[5] < sb.CONV_RATE), wobble_mm=float(1e3 * r[6]),
                                  converged_rate=bool(r[0] <= 1e3 * sb.CONV_ERR and r[4] < sb.CONV_RATE))
                             for r in m]
    except Exception as exc:  # a diverged run is a result, not a crash of the study
        rec['error'] = f'{type(exc).__name__}: {exc}'
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f'{robot_name}_{variant}.json').write_text(json.dumps(rec, indent=1))
    return rec


def write_table(robots, variants, table=TABLE, label='tab:ablation',
                intro=r'Ablation of Soft ID-CLF-QP on the set-point sequence. Each row removes or changes one '
                      r'ingredient; all other weights are those of Table~\ref{tab:params}.'):
    import sequence_benchmark as sb
    n = 4
    lines = [r'\begin{table}[t]', r'\centering',
             r'\caption{' + intro + r' Metrics as in '
             r'Table~\ref{tab:combined_benchmark}. $^{\dagger}$Not converged (SS error above '
             + f'{1e3 * sb.CONV_ERR:g}' + r'\,mm or SS error rate above ' + f'{1e3 * sb.CONV_RATE:g}'
             + r'\,mm/s).}',
             rf'\label{{{label}}}', r'\setlength{\tabcolsep}{4pt}', r'\renewcommand{\arraystretch}{1.15}',
             r'\resizebox{\linewidth}{!}{%', r'\begin{tabular}{llcccccccc}', r'\toprule',
             r'& & \multicolumn{4}{c}{\textbf{SS Error (mm)}} & '
             r'\multicolumn{4}{c}{\textbf{SS RMS $\boldsymbol{\dot{q}}$ (mrad/s)}} \\',
             r'\cmidrule(lr){3-6} \cmidrule(lr){7-10}',
             r'\textbf{Robot} & \textbf{Variant} & P1 & P2 & P3 & P4 & P1 & P2 & P3 & P4 \\', r'\midrule']
    for i, (robot_name, rlabel) in enumerate(robots):
        if i:
            lines.append(r'\midrule')
        for j, v in enumerate(variants):
            first = rf'\multirow{{{len(variants)}}}{{*}}{{{rlabel}}}' if j == 0 else ''
            path = OUT_DIR / f'{robot_name}_{v}.json'
            rec = json.loads(path.read_text()) if path.exists() else {}
            label = VARIANTS[v][0]
            if 'points' not in rec:
                lines.append(f'{first} & {label} & \\multicolumn{{{2 * n}}}{{c}}{{Diverged}} \\\\')
                continue
            cells = []
            for key in ('err_mm', 'qd_mrad'):
                for p in rec['points']:
                    s = f"{p[key]:.2f}" if round(p[key], 2) > 0 else '$<$0.01'
                    cells.append(s if p['converged'] else s + r'$^{\dagger}$')
            lines.append(f'{first} & {label} & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    table.write_text('\n'.join(lines) + '\n')
    print(f'wrote {table}')


# Paper Table III: points converged out of 4 per robot. Rows in paper order.
COUNT_TABLE = ROOT / 'tools' / 'hardware_figs' / 'figures' / 'table_ablation_counts.tex'
COUNT_VARIANTS = [
    ('ours', r'Soft ID-CLF-QP (ours)'),
    ('full_id', r'Full inverse dynamics (all rows hard)'),
    ('soft_rows_0p1', r'Soft unactuated rows, $\lambda_\mathrm{u}=0.1$'),
    ('soft_rows_1e3', r'Soft unactuated rows, $\lambda_\mathrm{u}=10^3$'),
    ('no_task', r'No task-acceleration cost ($w_1=0$)'),
    ('no_qdd', r'No joint-acceleration penalty ($w_2\to 0$)'),
    ('with_u', r'With input penalty ($w_3>0$)'),
    ('beta0', r'No kinetic energy in the CLF ($\beta=0$)'),
    ('no_slack', r'No actuated-row slack ($\lambda_\mathrm{s}=0$)'),
    ('no_clf', r'No CLF constraint'),
]
# Variants that leave a robot's controller unchanged, shown as "--": MyoHand has a muscle on every joint
# (n_act = n_v, so no unactuated rows), beta = 0 and no actuated-row slack; SpiRob has no actuated-row slack.
NOT_APPLICABLE = {'myohand': {'full_id', 'soft_rows_0p1', 'soft_rows_1e3', 'beta0', 'no_slack'},
                  'myohand5': {'full_id', 'soft_rows_0p1', 'soft_rows_1e3', 'beta0', 'no_slack'},
                  'spirob_horz': {'no_slack'}}


def write_count_table(robots, variants=COUNT_VARIANTS, table=COUNT_TABLE):
    """Paper-format ablation table: set points converged (of 4) per robot and variant."""
    import sequence_benchmark as sb
    lines = [r'\begin{table}[t]', r'\centering',
             r'\caption{Ablation of Soft ID-CLF-QP on the set-point sequence: set points converged out of 4 '
             r'(final error at most ' + f'{1e3 * sb.CONV_ERR:g}' + r'\,mm and drift below '
             + f'{1e3 * sb.CONV_RATE:g}' + r'\,mm/s over the last ' + f'{sb.SS_WINDOW:g}'
             + r'\,s of each hold). Each row changes one ingredient; all other weights are those of '
             r'Table~\ref{tab:params}; $w_3>0$ restores the earlier tuned input penalty (MyoHand 1.5, Helix 0.2, '
             r'SpiRob 1.5). $^{\ddagger}$QP failures during the run. --: the variant does not '
             r'change the controller on this robot.}',
             r'\label{tab:ablation}', r'\setlength{\tabcolsep}{5pt}', r'\renewcommand{\arraystretch}{1.15}',
             r'\begin{tabular}{l' + 'c' * len(robots) + '}', r'\toprule',
             r'\textbf{Variant} & ' + ' & '.join(rf'\textbf{{{lab}}}' for _, lab in robots) + r' \\',
             r'\midrule']
    for v, label in variants:
        cells = []
        for robot_name, _ in robots:
            if v in NOT_APPLICABLE.get(robot_name, ()):
                cells.append('--')
                continue
            path = OUT_DIR / f'{robot_name}_{v}.json'
            rec = json.loads(path.read_text()) if path.exists() else {}
            if 'points' not in rec:
                cells.append('diverged' if rec else '?')
                continue
            n = sum(p['converged'] for p in rec['points'])
            cells.append(f'{n}' + (r'$^{\ddagger}$' if rec.get('qp_failures') else ''))
        lines.append(f'{label} & ' + ' & '.join(cells) + r' \\')
        if v == 'ours':
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    table.write_text('\n'.join(lines) + '\n')
    print(f'wrote {table}')


# Paper ablation table in error terms (2026-12-23): per robot, the SS error over the four set points.
ERROR_TABLE = ROOT / 'tools' / 'hardware_figs' / 'figures' / 'table_ablation_errors.tex'


def _mm(v):
    return f'{v:.2f}' if v < 1 else f'{v:.1f}' if v < 10 else f'{v:.0f}'


def write_error_table(robots, variants=COUNT_VARIANTS, table=ERROR_TABLE):
    """Paper-format ablation table: mean (worst) SS error over the four set points, per robot and variant."""
    import sequence_benchmark as sb
    lines = [r'\begin{table}[t]', r'\centering',
             r'\caption{Ablation of Soft ID-CLF-QP on the set-point sequence: steady-state error in mm, mean (worst) over '
             r'the four set points, each averaged over the last ' + f'{sb.SS_WINDOW:g}' + r'\,s of its hold; on the '
             r'MyoHand, the mean over the five fingertips. Each row changes one ingredient; all other weights are those '
             r'of Table~\ref{tab:params}; $w_3>0$ restores the earlier tuned input penalty (MyoHand 1.5, Helix 0.2, '
             r'SpiRob 1.5). $^{\ddagger}$QP failures during the run. --: the variant does not change the controller on '
             r'this robot.}',
             r'\label{tab:ablation}', r'\setlength{\tabcolsep}{5pt}', r'\renewcommand{\arraystretch}{1.15}',
             r'\begin{tabular}{l' + 'c' * len(robots) + '}', r'\toprule',
             r'\textbf{Variant} & ' + ' & '.join(rf'\textbf{{{lab}}}' for _, lab in robots) + r' \\',
             r'\midrule']
    for v, label in variants:
        cells = []
        for robot_name, _ in robots:
            if v in NOT_APPLICABLE.get(robot_name, ()):
                cells.append('--')
                continue
            path = OUT_DIR / f'{robot_name}_{v}.json'
            rec = json.loads(path.read_text()) if path.exists() else {}
            if 'points' not in rec:
                cells.append('diverged' if rec else '?')
                continue
            e = np.array([p['err_mm'] for p in rec['points']])
            cells.append(f'{_mm(e.mean())} ({_mm(e.max())})' + (r'$^{\ddagger}$' if rec.get('qp_failures') else ''))
            print(f'{robot_name:12s} {v:14s} SS error mean {e.mean():8.2f} worst {e.max():8.2f} mm  '
                  f'qp failures {rec.get("qp_failures", 0)}')
        lines.append(f'{label} & ' + ' & '.join(cells) + r' \\')
        if v == 'ours':
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    table.write_text('\n'.join(lines) + '\n')
    print(f'wrote {table}')


def write_w1_table(robots):
    """Task-acceleration weight sweep: one row per factor, absolute w1 shown per robot."""
    import sequence_benchmark as sb
    n = 4
    lines = [r'\begin{table}[t]', r'\centering',
             r'\caption{Sensitivity of Soft ID-CLF-QP to the task-acceleration weight $w_1$, scaled from its tuned '
             r'value (factor 1, Table~\ref{tab:params}); all other weights fixed. Metrics as in '
             r'Table~\ref{tab:combined_benchmark}. $^{\dagger}$Not converged (SS error above '
             + f'{1e3 * sb.CONV_ERR:g}' + r'\,mm or SS error rate above ' + f'{1e3 * sb.CONV_RATE:g}'
             + r'\,mm/s).}',
             r'\label{tab:ablation_w1}', r'\setlength{\tabcolsep}{4pt}', r'\renewcommand{\arraystretch}{1.15}',
             r'\resizebox{\linewidth}{!}{%', r'\begin{tabular}{lccccccccc}', r'\toprule',
             r'& & \multicolumn{4}{c}{\textbf{SS Error (mm)}} & '
             r'\multicolumn{4}{c}{\textbf{SS RMS $\boldsymbol{\dot{q}}$ (mrad/s)}} \\',
             r'\cmidrule(lr){3-6} \cmidrule(lr){7-10}',
             r'\textbf{Robot} & $w_1$ & P1 & P2 & P3 & P4 & P1 & P2 & P3 & P4 \\', r'\midrule']
    for i, (robot_name, rlabel) in enumerate(robots):
        if i:
            lines.append(r'\midrule')
        for j, f in enumerate(W1_FACTORS):
            first = rf'\multirow{{{len(W1_FACTORS)}}}{{*}}{{{rlabel}}}' if j == 0 else ''
            path = OUT_DIR / f'{robot_name}_{w1_variant(f)}.json'
            rec = json.loads(path.read_text()) if path.exists() else {}
            w1 = rec.get('reg_task_acc')
            label = (f'{w1:g}' if w1 is not None else '?') + rf' ($\times{f:g}$)'
            if f == 1.0:
                label = rf'\textbf{{{label}}}'
            if 'points' not in rec:
                lines.append(f'{first} & {label} & \\multicolumn{{{2 * n}}}{{c}}{{Diverged}} \\\\')
                continue
            cells = []
            for key in ('err_mm', 'qd_mrad'):
                for p in rec['points']:
                    s = f"{p[key]:.2f}" if round(p[key], 2) > 0 else '$<$0.01'
                    cells.append(s if p['converged'] else s + r'$^{\dagger}$')
            lines.append(f'{first} & {label} & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    W1_TABLE.write_text('\n'.join(lines) + '\n')
    print(f'wrote {W1_TABLE}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--robots', nargs='+', default=[r for r, _ in ROBOTS], choices=[r for r, _ in ROBOTS + OTHER_ROBOTS])
    ap.add_argument('--variants', nargs='+', default=None, choices=list(VARIANTS),
                    help='default: the component ablation (ours, full_id, soft_unact, beta0, no_clf)')
    ap.add_argument('--w1-sweep', action='store_true',
                    help='sweep the task-acceleration weight w1 instead (factors W1_FACTORS)')
    ap.add_argument('--weights', action='store_true',
                    help='weight-off ablation (each tuned cost weight off alone) -> table_ablation_weights.tex')
    ap.add_argument('--jobs', type=int, default=6, help='parallel simulations')
    ap.add_argument('--table-only', action='store_true')
    ap.add_argument('--errors', action='store_true',
                    help='the paper table: SS error (mean and worst over the set points) per robot (table_ablation_errors.tex)')
    ap.add_argument('--counts', action='store_true',
                    help='the old paper table: set points converged per robot (table_ablation_counts.tex)')
    ap.add_argument('--_worker', nargs=2, metavar=('ROBOT', 'VARIANT'), help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._worker:
        print(json.dumps(run_one(*args._worker)))
        return
    if args.variants is None and (args.counts or args.errors):
        args.variants = [v for v, _ in COUNT_VARIANTS]
    if args.variants is None:
        args.variants = ([w1_variant(f) for f in W1_FACTORS] if args.w1_sweep
                         else WEIGHT_VARIANTS if args.weights else ABLATION_VARIANTS)
    if not args.table_only:
        pairs = [(r, v) for v in args.variants for r in args.robots
                 if not ((args.counts or args.errors) and v in NOT_APPLICABLE.get(r, ()))]

        def launch(pair):
            if pair[0] in DEMO_ROBOTS:
                cmd = [sys.executable, str(ROOT / 'tools' / 'sequence_demo_robots.py'), '--robots', pair[0],
                       '--variants', pair[1], '--jobs', '1']
            else:
                cmd = [sys.executable, __file__, '--_worker', *pair]
            subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f'done {pair[0]} {pair[1]}', flush=True)

        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(launch, pairs))
    robots = [rr for rr in ROBOTS + OTHER_ROBOTS if rr[0] in args.robots]
    if args.errors:
        write_error_table(robots)
    elif args.counts:
        write_count_table(robots)
    elif args.w1_sweep:
        write_w1_table(robots)
    elif args.weights:
        write_table(robots, [v for v in WEIGHT_VARIANTS if v in args.variants], WEIGHT_TABLE,
                    'tab:ablation_weights',
                    r'Weight ablation of Soft ID-CLF-QP on the set-point sequence. Each row switches off one '
                    r'tuned weight; all others are those of Table~\ref{tab:params}.')
    else:
        write_table(robots, [v for v in ABLATION_VARIANTS if v in args.variants])


if __name__ == '__main__':
    main()
