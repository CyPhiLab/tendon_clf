#!/usr/bin/env python3
"""Benchmark table for the set-point sequence runs (results/<robot>/<control>/sequence_<control>.csv).

Usage: python tools/sequence_benchmark.py [--out tools/hardware_figs/figures/table_sequence_benchmark.tex]
                                          [--robots tendon helix spirob_horz myofinger]
The default robots are the paper's three; add myofinger (MyoSuite's muscle finger) with --robots, and
pass --out so the paper table is not overwritten.

Every hold (one target, SEQUENCE_HOLD_SECONDS long) gives one value per metric; the table shows
mean +/- std over the holds:
  - steady-state error [mm]: mean |x - x_d| over the last SS_WINDOW s of the hold
  - settling time [s]: time after the switch until the tip stays within SETTLE_FRAC of the step
    (|x_d - x| at the switch) around where it ends up (its mean over the steady-state window);
    so it measures speed separately from accuracy
  - steady-state RMS qdot [mrad/s]: RMS over the hinge (angular) joints and the steady-state window
  - solve time [ms]: mean controller time per step (the CSV header's control_time); one number per run
A run counts as failed when there is no valid CSV for it (run_all.py stops a run that diverges and
writes nothing) or its trace is not finite. A CSV without qvel columns predates qdot logging and is
treated as stale, not as data.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sequence_targets import SEQUENCE_HOLD_SECONDS  # noqa: E402

# The paper's three robots are myohand, helix9 (labelled Helix) and spirob_horz; tendon (the four-link Finger) and helix
# (the joint-torque helix) were the earlier ones. helix9 and myohand runs come from tools/sequence_demo_robots.py.
ALL_ROBOTS = [('myohand', 'MyoHand'), ('helix9', 'Helix'), ('spirob_horz', 'SpiRob'), ('tendon', 'Finger'),
              ('helix', 'Helix (joint torque)'), ('myofinger', 'MyoFinger')]
DEFAULT_ROBOTS = ['myohand', 'helix9', 'spirob_horz']
ROBOTS = [r for r in ALL_ROBOTS if r[0] in DEFAULT_ROBOTS]   # set from --robots in main()
PLATFORMS = {1: 'one', 2: 'two', 3: 'three', 4: 'four'}
CONTROLLERS = [('clf_qp', 'CLF-QP'), ('id_clf_qp', 'Soft ID-CLF-QP (ours)'), ('impedance', 'IC'),
               ('uosc', 'UIC'), ('impedance_QP', 'IC-QP')]
MODELS = {'tendon': 'mujoco_models/tendon/tendon_horz_control.xml',     # as robot.MODEL_PATH_OVERRIDES
          'helix': 'mujoco_models/helix/helix_horz_control.xml',
          'spirob_horz': 'mujoco_models/spirob/spirob_horz_control.xml',
          'myofinger': 'mujoco_models/myofinger/myofinger_control.xml',
          'helix9': 'mujoco_models/helix/helix_tendon_control.xml',
          'myohand': 'mujoco_models/myohand/myohand_control.xml'}
SS_WINDOW = 2.0      # s at the end of each hold
SETTLE_FRAC = 0.05   # settling band, fraction of the step
DIGITS = {'err': 2, 'settle': 2, 'qd': 1, 'solve': 2}   # printed decimals per column
FAIL_FRAC = 0.5      # failed convergence: steady-state error above this fraction of the step (mean over holds)
CONV_ERR = 0.02      # per-point convergence: mean SS error <= 2 cm ...
CONV_RATE = 1e-3     # ... and drift < 1 mm/s: |slope| of a line fit to |e| over the SS window. (Until 2026-12-19 this
                     # was the mean |d|e|/dt|, which also counts a steady sub-mm wobble; that is now reported as
                     # the SS wobble, the peak-to-peak |e| over the window.)


def hinge_dofs(robot):
    m = mujoco.MjModel.from_xml_path(str(ROOT / MODELS[robot]))
    return np.array([m.jnt_dofadr[j] for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE])


def load(robot, control):
    path = ROOT / 'results' / robot / control / f'sequence_{control}.csv'
    if not path.exists():
        return None, 'no CSV'
    header = {}
    with open(path) as f:
        lines = f.readlines()
    for line in lines:
        if m := re.match(r'#\s*(\w+),([-+\deE.]+)', line):
            header[m.group(1)] = float(m.group(2))
    rows = list(csv.DictReader(l for l in lines if l.strip() and not l.startswith('#')))
    qcols = sorted((c for c in rows[0] if re.fullmatch(r'qvel\d+', c)), key=lambda c: int(c[4:]))
    if not qcols:
        return None, 'stale CSV (no qvel)'
    run = dict(t=np.array([float(r['time']) for r in rows]),
               x=np.array([json.loads(r['x_log']) for r in rows], float),
               xd=np.array([json.loads(r['xd_log']) for r in rows], float),
               qd=np.array([[float(r[c]) for c in qcols] for r in rows])[:, hinge_dofs(robot)],
               solve_ms=1e3 * header.get('control_time', np.nan))
    if not all(np.isfinite(v).all() for v in (run['x'], run['qd'])):
        return None, 'non-finite trace'
    return run, None


def hold_metrics(run):
    t, x, xd, qd = run['t'], run['x'], run['xd'], run['qd']
    starts = np.r_[0, np.nonzero(np.any(np.diff(xd, axis=0) != 0, axis=1))[0] + 1]
    ends = np.r_[starts[1:], len(t)]
    out = []
    for a, b in zip(starts, ends):
        th = t[a:b]
        if th[-1] - th[0] < SS_WINDOW + 1.0:
            continue                                     # a partial hold at the end of the run
        ss = th >= th[-1] - SS_WINDOW
        err = np.linalg.norm(x[a:b] - xd[a:b], axis=1)
        x_ss = x[a:b][ss].mean(axis=0)
        band = SETTLE_FRAC * np.linalg.norm(xd[a] - x[a])   # the step: distance to go at the switch
        outside = np.nonzero(np.linalg.norm(x[a:b] - x_ss, axis=1) > band)[0]
        settle = th[outside[-1] + 1] - th[0] if len(outside) and outside[-1] + 1 < len(th) else 0.0
        if len(outside) and outside[-1] + 1 >= len(th):
            settle = np.nan                              # never settled within the hold
        step = np.linalg.norm(xd[a] - x[a])
        rate = np.mean(np.abs(np.gradient(err[ss], th[ss])))   # task-space error rate [m/s] (counts wobble)
        drift = abs(np.polyfit(th[ss], err[ss], 1)[0])         # |slope| of the error over the window [m/s]
        wobble = err[ss].max() - err[ss].min()                 # peak-to-peak error over the window [m]
        out.append((1e3 * err[ss].mean(), settle, np.sqrt(np.mean(qd[a:b][ss] ** 2)), err[ss].mean() / step, rate,
                    drift, wobble))
    return np.array(out)


def fmt(mean, std, digits, bold):
    s = f'{mean:.{digits}f} $\\pm$ {std:.{digits}f}'
    return f'\\textbf{{{s}}}' if bold else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=ROOT / 'tools' / 'hardware_figs' / 'figures' / 'table_sequence_benchmark.tex')
    ap.add_argument('--robots', nargs='+', default=DEFAULT_ROBOTS, choices=[r for r, _ in ALL_ROBOTS])
    args = ap.parse_args()
    global ROBOTS
    ROBOTS = [r for r in ALL_ROBOTS if r[0] in args.robots]

    lines = [r'\begin{table}[t]', r'\centering',
             r'\caption{Combined benchmark comparison for sequential set point tracking across ' + PLATFORMS[len(ROBOTS)] + r' robot '
             r'platforms (mean $\pm$ std over the ' + f'{SEQUENCE_HOLD_SECONDS:g}' + r'\,s set-point holds). '
             r'$^{\dagger}$Some holds did not settle. $^{\ddagger}$Failed convergence: steady-state error above '
             + f'{100 * FAIL_FRAC:.0f}' + r'\,\% of the step.}',
             r'\label{tab:combined_benchmark}', r'\resizebox{0.99\linewidth}{!}{%',
             r'\begin{tabular}{|c|c|c|c|c|c|}', r'\hline',
             r'\textbf{Robot} & \textbf{Controller} & \textbf{SS Error (mm)} & \textbf{Settling (s)} & '
             r'\textbf{SS RMS $\boldsymbol{\dot{q}}$ (mrad/s)} & \textbf{Solve (ms)} \\', r'\hline']
    for robot, rlabel in ROBOTS:
        stats, notes = {}, {}
        for control, _ in CONTROLLERS:
            run, why = load(robot, control)
            if run is None:
                notes[control] = why
                continue
            m = hold_metrics(run)
            stats[control] = dict(err=(np.mean(m[:, 0]), np.std(m[:, 0])),
                                  settle=(np.nanmean(m[:, 1]), np.nanstd(m[:, 1]), int(np.isnan(m[:, 1]).sum())),
                                  qd=(1e3 * np.mean(m[:, 2]), 1e3 * np.std(m[:, 2])), solve=run['solve_ms'], n=len(m),
                                  converged=np.mean(m[:, 3]) <= FAIL_FRAC, ratio=np.mean(m[:, 3]))
        ok = [s for s in stats.values() if s['converged']]       # failed runs are not ranked
        # best as printed (rounded), so equal entries are all bold
        best = {k: min(round(s[k][0] if k != 'solve' else s[k], DIGITS[k]) for s in ok)
                for k in ('err', 'settle', 'qd', 'solve')} if ok else {}
        for i, (control, clabel) in enumerate(CONTROLLERS):
            first = rf'\multirow{{{len(CONTROLLERS)}}}{{*}}{{{rlabel}}}' if i == 0 else ''
            if control not in stats:
                lines.append(f'{first}& {clabel} & \\multicolumn{{4}}{{c|}}{{Failed (diverged)}} \\\\')
                print(f'{rlabel:6s} {clabel:24s} FAILED: {notes[control]}')
                continue
            s = stats[control]
            win = (lambda k, v: s['converged'] and round(v, DIGITS[k]) == best[k])
            if s['converged']:
                settle = fmt(*s['settle'][:2], 2, win('settle', s['settle'][0]))
                if s['settle'][2]:
                    settle += f'$^{{\\dagger}}$'
            else:
                settle = r'--$^{\ddagger}$'
            cells = [fmt(*s['err'], 2, win('err', s['err'][0])), settle,
                     fmt(*s['qd'], 1, win('qd', s['qd'][0])),
                     (r'\textbf{%.2f}' if win('solve', s['solve']) else '%.2f') % s['solve']]
            lines.append(f'{first}& {clabel} & ' + ' & '.join(cells) + r' \\')
            print(f'{rlabel:6s} {clabel:24s} err {s["err"][0]:8.2f} +/- {s["err"][1]:7.2f} mm  '
                  f'settle {s["settle"][0]:5.2f} +/- {s["settle"][1]:5.2f} s (unsettled {s["settle"][2]}/{s["n"]})  '
                  f'qd {s["qd"][0]:.4f} +/- {s["qd"][1]:.4f}  solve {s["solve"]:.2f} ms  '
                  f'err/step {s["ratio"]:.2f}{"" if s["converged"] else "  FAILED CONVERGENCE"}')
        lines.append(r'\hline')
    lines += [r'\end{tabular}}', r'\end{table}']
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text('\n'.join(lines) + '\n')
    print(f'wrote {args.out}')
    per_point_table(args.out.with_name('table_sequence_per_point.tex'))


def per_point_table(out, n_points=5):
    """SS error and SS wobble for each hold (P1..P4 and the return to P1, P1').

    A set point counts as converged when, over its steady-state window, the mean error is at most
    CONV_ERR and the error's drift (|slope| of a line fit) is below CONV_RATE; other cells read Failed (a whole row
    when no point converges).
    """
    pts = [f'P{k + 1}' for k in range(min(n_points, 4))] + (["P1$'$"] if n_points > 4 else [])
    cols = 'll' + 'c' * (2 * n_points)
    lines = [r'\begin{table}[t]', r'\centering',
             r'\caption{Sequential set-point tracking performance across ' + PLATFORMS[len(ROBOTS)] + r' robot platforms, per set point '
             r'(first ' + f'{SEQUENCE_HOLD_SECONDS:g}' + r'\,s hold at each point). Steady-state (SS) values are '
             r'averaged over the last ' + f'{SS_WINDOW:g}' + r'\,s of the hold. A set point is converged when its '
             r'SS error is at most ' + f'{1e3 * CONV_ERR:g}' + r'\,mm and the error drifts by less than '
             + f'{1e3 * CONV_RATE:g}' + r'\,mm/s over the window (slope of a line fit to $\|e\|$); '
             r'otherwise it is marked Failed. SS wobble is the peak-to-peak $\|e\|$ over the window. Bold values '
             r'indicate the best performance among converged controllers for each platform and set point.}',
             r'\label{tab:combined_benchmark}', r'\setlength{\tabcolsep}{4pt}', r'\renewcommand{\arraystretch}{1.15}',
             r'\resizebox{\linewidth}{!}{%', rf'\begin{{tabular}}{{{cols}}}', r'\toprule',
             rf'& & \multicolumn{{{n_points}}}{{c}}{{\textbf{{SS Error (mm)}}}} & '
             rf'\multicolumn{{{n_points}}}{{c}}{{\textbf{{SS wobble (mm)}}}} \\',
             rf'\cmidrule(lr){{3-{2 + n_points}}} \cmidrule(lr){{{3 + n_points}-{2 + 2 * n_points}}}',
             r'\textbf{Robot} & \textbf{Controller} & ' + ' & '.join(pts + pts) + r' \\', r'\midrule']
    for r_i, (robot, rlabel) in enumerate(ROBOTS):
        rows = {}
        for control, _ in CONTROLLERS:
            run, _ = load(robot, control)
            if run is None:
                continue
            m = hold_metrics(run)[:n_points]
            rows[control] = dict(err=m[:, 0], qd=1e3 * m[:, 6], rate=1e3 * m[:, 5],
                                 conv=(m[:, 0] <= 1e3 * CONV_ERR) & (m[:, 5] < CONV_RATE))
        best = {}
        for k in ('err', 'qd'):
            vals = np.array([np.where(r['conv'], np.round(r[k], 2), np.inf) for r in rows.values()])
            best[k] = vals.min(axis=0)
        if r_i:
            lines.append(r'\midrule')
        for i, (control, clabel) in enumerate(CONTROLLERS):
            first = rf'\multirow{{{len(CONTROLLERS)}}}{{*}}{{{rlabel}}}' if i == 0 else ''
            if control not in rows:
                lines.append(f'{first} & {clabel} & \\multicolumn{{{2 * n_points}}}{{c}}{{Failed}} \\\\')
                print(f'{rlabel:6s} {clabel:24s} diverged')
                continue
            r = rows[control]
            if not r['conv'].any():
                lines.append(f'{first} & {clabel} & \\multicolumn{{{2 * n_points}}}{{c}}{{Failed}} \\\\')
                continue
            cells = []
            for k in ('err', 'qd'):
                for j, v in enumerate(r[k]):
                    s = f'{v:.2f}' if round(v, 2) > 0 else '$<$0.01'
                    if r['conv'][j] and round(v, 2) == best[k][j]:
                        s = rf'\textbf{{{s}}}'
                    if not r['conv'][j]:
                        s = 'Failed'
                    cells.append(s)
            lines.append(f'{first} & {clabel} & ' + ' & '.join(cells) + r' \\')
            print(f'{rlabel:6s} {clabel:24s} ' + '  '.join(
                f'P{j + 1} {r["err"][j]:7.2f}mm drift {r["rate"][j]:6.3f}mm/s {"ok" if r["conv"][j] else "FAIL"}'
                for j in range(len(r['err']))))
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    out.write_text('\n'.join(lines) + '\n')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
