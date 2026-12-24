#!/usr/bin/env python3
"""Controller-parameter table (label tab:params) read from robot.py, so the paper shows what the code runs.

Usage (repo root): uv run python tools/params_table.py [--robots tendon helix spirob_horz ...]
Writes tools/hardware_figs/figures/table_params.tex. Gains are the set-point gains each robot x controller gets from
robot.py; the planning benchmark's tuned baseline gains (planning/track_plan.py TUNED) scale these.
"""
import argparse
import contextlib
import io
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robot import Robot  # noqa: E402

LABELS = {'tendon': 'Finger', 'helix': 'Helix (joint torque)', 'helix9': 'Helix', 'spirob_horz': 'SpiRob',
          'myohand': 'MyoHand', 'myohand5': 'MyoHand'}
SCHEMES = [('impedance', 'IC'), ('uosc', 'UIC'), ('impedance_QP', 'IC-QP'), ('clf_qp', 'CLF-QP'),
           ('id_clf_qp', 'Ours')]


def g(x):
    if abs(x) >= 1e-3 or x == 0:
        return f'{x:g}'
    m, e = f'{x:.0e}'.split('e')
    return rf'${"" if m == "1" else m + r"{\times}"}10^{{{int(e)}}}$'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--robots', nargs='+', default=['myohand5', 'helix9', 'spirob_horz'])
    ap.add_argument('--out', default=str(ROOT / 'tools' / 'hardware_figs' / 'figures' / 'table_params.tex'))
    a = ap.parse_args()
    R = {}
    sys.path.insert(0, str(ROOT / 'tools'))
    import sequence_demo_robots as sdr
    with contextlib.redirect_stdout(io.StringIO()):
        for name in a.robots:
            if name in sdr.TUNED:
                # helix9 and MyoHand run in their demo loops with the baselines' tuned gains (sequence_demo_robots).
                hx = sdr.make(name)[0]
                R[name] = {s: hx.robots[sdr.demo_name(name, s)] for s, _ in SCHEMES}
                for s, kv in sdr.TUNED[name].items():
                    sdr.apply_tuned(R[name][s], kv)
            else:
                R[name] = {s: Robot(name, s) for s, _ in SCHEMES}
    cols = 'l' + 'c' * len(a.robots)
    head = r'\textbf{Parameter} & ' + ' & '.join(rf'\textbf{{{LABELS.get(n, n)}}}' for n in a.robots) + r' \\'
    lines = [r'\begin{table}[t]', r'\centering',
             r'\caption{Controller parameters (from \texttt{robot.py}). $K_d = 2\sqrt{K_p}$ unless stated. '
             r'Ours: $w_1$ task acceleration, $w_2$ joint acceleration, $w_3$ input, $\rho$ CLF slack, $\varepsilon$ '
             r'CLF rate, $\beta$ kinetic energy, $\lambda_s$ actuated-row slack (-- = off). CLF-QP on the MyoHand and '
             r'the Helix is solved over the inputs.}',
             r'\label{tab:params}', r'\setlength{\tabcolsep}{4pt}', rf'\begin{{tabular}}{{{cols}}}', r'\toprule', head,
             r'\midrule']
    for s, lab in SCHEMES:
        kp = [R[n][s].Kp for n in a.robots]
        kd = [R[n][s].Kd for n in a.robots]
        std = all(np.isclose(d, 2 * np.sqrt(p)) for p, d in zip(kp, kd))
        lines.append(rf'$K_p$ ({lab}) & ' + ' & '.join(g(p) for p in kp) + r' \\')
        if not std:
            lines.append(rf'$K_d$ ({lab}) & ' + ' & '.join(f'{d:.3g}' for d in kd) + r' \\')
    for s, lab, attrs in [('impedance_QP', 'IC-QP', [('reg_task_acc', '$w_1$'), ('reg_qdd', '$w_2$'), ('reg_u', '$w_3$')]),
                          ('clf_qp', 'CLF-QP', [('reg_task_acc', '$w_1$'), ('e', r'$\varepsilon$ (s)')])]:
        for attr, sym in attrs:
            lines.append(f'{sym} ({lab}) & ' + ' & '.join(g(float(getattr(R[n][s], attr))) for n in a.robots) + r' \\')
    lines.append(r'\midrule')
    o = {n: R[n]['id_clf_qp'] for n in a.robots}
    for attr, sym in [('reg_task_acc', '$w_1$'), ('reg_qdd', '$w_2$'), ('reg_u', '$w_3$'), ('reg_dl', r'$\rho$'),
                      ('e', r'$\varepsilon$ (s)'), ('beta', r'$\beta$'), ('act_slack', r'$\lambda_s$')]:
        vals = [float(getattr(o[n], attr, 0.0) or 0.0) for n in a.robots]
        cells = ['--' if attr == 'act_slack' and v == 0 else g(v) for v in vals]
        lines.append(f'{sym} & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    Path(a.out).write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
