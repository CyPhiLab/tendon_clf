#!/usr/bin/env python3
"""Benchmark table for the set-point sequence runs (results/<robot>/<control>/sequence_<control>.csv).

Usage: python tools/sequence_benchmark.py [--out tools/hardware_figs/figures/table_sequence_benchmark.tex]
                                          [--robots tendon helix spirob_horz myofinger]
The default robots are the paper's three; add myofinger (MyoSuite's muscle finger) with --robots, and
pass --out so the paper table is not overwritten.

Every hold (one target, SEQUENCE_HOLD_SECONDS long) gives one value per metric. The table shows the steady-state error
as mean / median / worst over the holds, and mean +/- std for the others:
  - steady-state error [mm]: mean tip error over the last SS_WINDOW s of the hold. The tip error is |x - x_d|, or on
    the five-fingertip MyoHand (myohand5, x = 15 stacked tip coordinates) the mean over the five tips of each tip's
    distance to its target (tip_error)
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
ALL_ROBOTS = [('myohand5', 'MyoHand'), ('helix9', 'Helix'), ('spirob_horz', 'SpiRob'), ('tendon', 'Finger'),
              ('helix', 'Helix (joint torque)'), ('myofinger', 'MyoFinger'), ('myohand', 'MyoHand (index tip)')]
# The paper's MyoHand is the five-fingertip hand (myohand5, 2026-12-23); myohand (index fingertip only) is kept for reference.
DEFAULT_ROBOTS = ['myohand5', 'helix9', 'spirob_horz']
ROBOTS = [r for r in ALL_ROBOTS if r[0] in DEFAULT_ROBOTS]   # set from --robots in main()
PLATFORMS = {1: 'one', 2: 'two', 3: 'three', 4: 'four'}
CONTROLLERS = [('clf_qp', 'CLF-QP'), ('id_clf_qp', 'Soft ID-CLF-QP (ours)'), ('impedance', 'IC'),
               ('uosc', 'UIC'), ('impedance_QP', 'IC-QP')]
MODELS = {'tendon': 'mujoco_models/tendon/tendon_horz_control.xml',     # as robot.MODEL_PATH_OVERRIDES
          'helix': 'mujoco_models/helix/helix_horz_control.xml',
          'spirob_horz': 'mujoco_models/spirob/spirob_horz_control.xml',
          'myofinger': 'mujoco_models/myofinger/myofinger_control.xml',
          'helix9': 'mujoco_models/helix/helix_tendon_control.xml',
          'myohand': 'mujoco_models/myohand/myohand_control.xml',
          'myohand5': 'mujoco_models/myohand/myohand5_control.xml'}
SS_WINDOW = 2.0      # s at the end of each hold
SETTLE_FRAC = 0.05   # settling band, fraction of the step
DIGITS = {'err': 2, 'settle': 2, 'qd': 1, 'solve': 2}   # printed decimals per column
FAIL_FRAC = 0.5      # footnote only: steady-state error above this fraction of the step (mean over holds)
CONV_ERR = 0.02      # footnote only (per point): mean SS error <= 2 cm ...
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


def tip_error(x, xd):
    """Tip error per row [m]: |x - x_d| for one tracked point; for several (x = stacked 3-D tips, as on myohand5) the
    mean over the tips of each tip's distance to its target."""
    d = np.asarray(x, float) - np.asarray(xd, float)
    return np.linalg.norm(d.reshape(d.shape[:-1] + (-1, 3)), axis=-1).mean(axis=-1)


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
        err = tip_error(x[a:b], xd[a:b])
        x_ss = x[a:b][ss].mean(axis=0)
        band = SETTLE_FRAC * tip_error(x[a], xd[a])   # the step: distance to go at the switch
        outside = np.nonzero(tip_error(x[a:b], x_ss) > band)[0]
        settle = th[outside[-1] + 1] - th[0] if len(outside) and outside[-1] + 1 < len(th) else 0.0
        if len(outside) and outside[-1] + 1 >= len(th):
            settle = np.nan                              # never settled within the hold
        step = tip_error(x[a], xd[a])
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
             r'platforms. SS error: mean / median / worst over the ' + f'{SEQUENCE_HOLD_SECONDS:g}' + r'\,s set-point holds '
             r'of the error averaged over the last ' + f'{SS_WINDOW:g}' + r'\,s of each hold; on the MyoHand the error is the '
             r'mean over the five fingertips of each tip\textquotesingle s distance to its target. Other columns: mean $\pm$ std '
             r'over the holds. Bold: best per robot. $^{\dagger}$Some holds did not settle. $^{\ddagger}$SS error above '
             + f'{100 * FAIL_FRAC:.0f}' + r'\,\% of the step on average. On the MyoHand and the Helix, CLF-QP is solved over '
             r'the inputs; solved over the task acceleration, its QP has no solution at nearly every step there.}',
             r'\label{tab:combined_benchmark}', r'\resizebox{0.99\linewidth}{!}{%',
             r'\begin{tabular}{|c|c|c|c|c|c|}', r'\hline',
             r'\textbf{Robot} & \textbf{Controller} & \textbf{SS Error (mm)} & \textbf{Settling (s)} & '
             r'\textbf{SS RMS $\boldsymbol{\dot{q}}$ (mrad/s)} & \textbf{Solve (ms)} \\',
             r' & & mean / median / worst & & & \\', r'\hline']
    for robot, rlabel in ROBOTS:
        stats, notes = {}, {}
        for control, _ in CONTROLLERS:
            run, why = load(robot, control)
            if run is None:
                notes[control] = why
                continue
            m = hold_metrics(run)
            stats[control] = dict(err=(np.mean(m[:, 0]), np.median(m[:, 0]), np.max(m[:, 0])),
                                  settle=(np.nanmean(m[:, 1]), np.nanstd(m[:, 1]), int(np.isnan(m[:, 1]).sum())),
                                  qd=(1e3 * np.mean(m[:, 2]), 1e3 * np.std(m[:, 2])), solve=run['solve_ms'], n=len(m),
                                  large=np.mean(m[:, 3]) > FAIL_FRAC, ratio=np.mean(m[:, 3]))
        ok = list(stats.values())       # every run is ranked; a large error is only footnoted
        # best as printed (rounded), so equal entries are all bold
        best = {k: min(round(s[k][0] if k != 'solve' else s[k], DIGITS[k]) for s in ok if np.isfinite(s[k][0] if k != 'solve' else s[k]))
                for k in ('err', 'settle', 'qd', 'solve')} if ok else {}
        for i, (control, clabel) in enumerate(CONTROLLERS):
            first = rf'\multirow{{{len(CONTROLLERS)}}}{{*}}{{{rlabel}}}' if i == 0 else ''
            if control not in stats:
                lines.append(f'{first}& {clabel} & \\multicolumn{{4}}{{c|}}{{Failed (diverged)}} \\\\')
                print(f'{rlabel:6s} {clabel:24s} FAILED: {notes[control]}')
                continue
            s = stats[control]
            win = (lambda k, v: np.isfinite(v) and round(v, DIGITS[k]) == best.get(k))
            if np.isfinite(s['settle'][0]):
                settle = fmt(*s['settle'][:2], 2, win('settle', s['settle'][0]))
                if s['settle'][2]:
                    settle += f'$^{{\\dagger}}$'
            else:
                settle = r'--$^{\dagger}$'
            e_mean, e_med, e_max = s['err']
            err = (rf'\textbf{{{e_mean:.2f}}}' if win('err', e_mean) else f'{e_mean:.2f}') + f' / {e_med:.2f} / {e_max:.2f}'
            if s['large']:
                err += r'$^{\ddagger}$'
            cells = [err, settle, fmt(*s['qd'], 1, win('qd', s['qd'][0])),
                     (r'\textbf{%.2f}' if win('solve', s['solve']) else '%.2f') % s['solve']]
            lines.append(f'{first}& {clabel} & ' + ' & '.join(cells) + r' \\')
            print(f'{rlabel:6s} {clabel:24s} err mean {e_mean:8.2f} median {e_med:8.2f} worst {e_max:8.2f} mm  '
                  f'settle {s["settle"][0]:5.2f} +/- {s["settle"][1]:5.2f} s (unsettled {s["settle"][2]}/{s["n"]})  '
                  f'qd {s["qd"][0]:.4f} +/- {s["qd"][1]:.4f}  solve {s["solve"]:.2f} ms  '
                  f'err/step {s["ratio"]:.2f}{"  (above half the step)" if s["large"] else ""}')
        lines.append(r'\hline')
    lines += [r'\end{tabular}}', r'\end{table}']
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text('\n'.join(lines) + '\n')
    print(f'wrote {args.out}')
    per_point_table(args.out.with_name('table_sequence_per_point.tex'))


def per_point_table(out, n_points=5):
    """SS error and SS wobble for each hold (P1..P4 and the return to P1, P1'), as errors: every cell is a number.

    A dagger marks a set point whose error is still drifting (|slope| of a line fit to the error over the SS window of
    at least CONV_RATE); there is no pass/fail threshold on the error itself.
    """
    pts = [f'P{k + 1}' for k in range(min(n_points, 4))] + (["P1$'$"] if n_points > 4 else [])
    cols = 'll' + 'c' * (2 * n_points)
    lines = [r'\begin{table}[t]', r'\centering',
             r'\caption{Sequential set-point tracking across ' + PLATFORMS[len(ROBOTS)] + r' robot platforms, per set point '
             r'(first ' + f'{SEQUENCE_HOLD_SECONDS:g}' + r'\,s hold at each point). Steady-state (SS) values are '
             r'averaged over the last ' + f'{SS_WINDOW:g}' + r'\,s of the hold. SS error: tip distance from the target; '
             r'on the MyoHand, the mean over the five fingertips. SS wobble: peak-to-peak error over the window. '
             r'$^{\dagger}$Error still drifting (more than ' + f'{1e3 * CONV_RATE:g}' + r'\,mm/s, slope of a line fit). '
             r'Bold: best per platform and set point.}',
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
            rows[control] = dict(err=m[:, 0], qd=1e3 * m[:, 6], rate=1e3 * m[:, 5], drifting=m[:, 5] >= CONV_RATE)
        best = {}
        for k in ('err', 'qd'):
            n = min(len(r[k]) for r in rows.values()) if rows else 0
            best[k] = np.array([r[k][:n] for r in rows.values()]).round(2).min(axis=0) if rows else []
        if r_i:
            lines.append(r'\midrule')
        for i, (control, clabel) in enumerate(CONTROLLERS):
            first = rf'\multirow{{{len(CONTROLLERS)}}}{{*}}{{{rlabel}}}' if i == 0 else ''
            if control not in rows:
                lines.append(f'{first} & {clabel} & \\multicolumn{{{2 * n_points}}}{{c}}{{Failed (diverged)}} \\\\')
                print(f'{rlabel:6s} {clabel:24s} diverged')
                continue
            r = rows[control]
            cells = []
            for k in ('err', 'qd'):
                for j, v in enumerate(r[k]):
                    c = f'{v:.2f}' if round(v, 2) > 0 else '$<$0.01'
                    if j < len(best[k]) and round(v, 2) == best[k][j]:
                        c = rf'\textbf{{{c}}}'
                    if k == 'err' and r['drifting'][j]:
                        c += r'$^{\dagger}$'
                    cells.append(c)
            lines.append(f'{first} & {clabel} & ' + ' & '.join(cells) + r' \\')
            print(f'{rlabel:6s} {clabel:24s} ' + '  '.join(
                f'P{j + 1} {r["err"][j]:7.2f}mm drift {r["rate"][j]:6.3f}mm/s' for j in range(len(r['err']))))
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    out.write_text('\n'.join(lines) + '\n')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
