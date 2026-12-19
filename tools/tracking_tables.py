#!/usr/bin/env python3
"""Paper tables for the SpiRob planning benchmark (tracking mode, distance from the plan).

  table_tracking.tex           controllers on all 30 committed plans and on the 16 held-out plans (mean / median /
                               worst over plans of each plan's mean distance); baselines at their tuned gains
  table_tracking_ablation.tex  ID-CLF-QP with one ingredient changed (results/planning/ablation, planning/ablate.py)

Usage (repo root): uv run python tools/tracking_tables.py [--check]
--check also prints the paper's earlier Table II (the 15 mjtrajopt plans only) for comparison.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRACK = ROOT / 'results' / 'planning' / 'tracking'
ABL = ROOT / 'results' / 'planning' / 'ablation' / 'results.jsonl'
FIG = ROOT / 'tools' / 'hardware_figs' / 'figures'

ROWS = [('CLF-QP tuned', 'CLF-QP'), ('ID-CLF-QP', r'\textbf{Soft ID-CLF-QP (ours)}'), ('IC tuned', 'IC'),
        ('UIC tuned', 'UIC'), ('IC-QP tuned', 'IC-QP'), ('MJPC tracker', r'MPC$^{*}$')]
ABL_ROWS = [('ours', r'\textbf{Soft ID-CLF-QP (ours)}'), ('full-id', 'Hard unactuated dynamics (full ID)'),
            ('no-clf', 'No CLF constraint'), ('beta0', r'No kinetic energy in the CLF ($\beta=0$)'),
            ('beta200', r'$\beta=200$ (instead of 50)'), ('with-u', r'With input penalty ($w_3=1.5$)')]


def tracking_rows():
    out = []
    for f in sorted(TRACK.glob('*/*/*/results.json')):
        r = json.loads(f.read_text())['results']
        s, pl, path = f.parts[-4:-1]
        for k, v in r.items():
            out.append(dict(variant=k.split(':', 1)[1], set=s, planner=pl, path=path, plan_mean=v['plan_mean'],
                            stop=v.get('stop', '')))
    # Ours is re-run with every change to its weights by planning/ablate.py ('ours', the same trial as track_plan.py
    # with the current robot.py), so take it from there when that run covers every plan.
    abl = [json.loads(l) for l in ABL.read_text().splitlines()] if ABL.exists() else []
    ours = [dict(r, variant='ID-CLF-QP') for r in abl if r['variant'] == 'ours']
    if len(ours) == len({(r['set'], r['planner'], r['path']) for r in out}):
        out = [r for r in out if r['variant'] != 'ID-CLF-QP'] + ours
    return out


def stats(rows, v, keep):
    m = np.array([1e3 * r['plan_mean'] for r in rows if r['variant'] == v and keep(r)])
    return (m.mean(), np.median(m), m.max(), len(m)) if len(m) else None


def cells(st, best):
    out = []
    for i, x in enumerate(st[:3]):
        s = f'{x:.1f}'
        out.append(rf'\textbf{{{s}}}' if best is not None and abs(x - best[i]) < 1e-9 else s)
    return out


def table(rows, spec, caption, label, path, note_mpc):
    groups = [('All 30 plans', lambda r: True), ('Held-out 16 plans', lambda r: r['set'] == 'heldout')]
    st = {v: [stats(rows, v, g) for _, g in groups] for v, _ in spec}
    real = [v for v, _ in spec if v != 'MJPC tracker']
    best = [tuple(min(st[v][gi][i] for v in real if st[v][gi]) for i in range(3)) for gi in range(len(groups))]
    lines = [r'\begin{table}[t]', r'\centering', r'\caption{' + caption + '}', rf'\label{{{label}}}',
             r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{lcccccc}', r'\toprule',
             ' & ' + ' & '.join(rf'\multicolumn{{3}}{{c}}{{{g}}}' for g, _ in groups) + r' \\',
             r'\cmidrule(lr){2-4} \cmidrule(lr){5-7}',
             r'\textbf{Controller} & Mean & Median & Worst & Mean & Median & Worst \\', r'\midrule']
    for v, name in spec:
        c = []
        for gi in range(len(groups)):
            s = st[v][gi]
            c += cells(s, None if v == 'MJPC tracker' else best[gi]) if s else ['--'] * 3
        lines.append(f'{name} & ' + ' & '.join(c) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    path.write_text('\n'.join(lines) + '\n')
    print(f'wrote {path}')
    for v, name in spec:
        print(f'  {v:16s}', '  '.join('--' if s is None else f'{s[0]:6.1f} {s[1]:6.1f} {s[2]:6.1f} (n={s[3]})'
                                      for s in st[v]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    rows = tracking_rows()
    table(rows, ROWS,
          r'SpiRob tracking of planned trajectories: distance between the tip and the plan (mm), mean, median and worst '
          r'over plans of each plan\textquotesingle s mean. 30 plans (15 desired paths, each planned by CEM trajectory '
          r'optimization and by MJPC); the 16 held-out plans were never used to choose gains. Baseline gains are the best '
          r'of a 12-point grid on the other 14 plans. $^{*}$MJPC as a tracker: not real time (about 0.15$\times$), '
          r'perfect model, 0.5\,s preview.',
          'tab:tracking', FIG / 'table_tracking.tex', True)
    if ABL.exists():
        arows = [json.loads(l) for l in ABL.read_text().splitlines()]
        table(arows, ABL_ROWS,
              r'Ablation of Soft ID-CLF-QP on SpiRob trajectory tracking: distance from the plan (mm) with one '
              r'ingredient changed; all other weights as in Table~\ref{tab:params}. No run diverged.',
              'tab:tracking_ablation', FIG / 'table_tracking_ablation.tex', False)
    if a.check:
        print('\npaper Table II check (15 mjtrajopt plans): mean median worst')
        for v, _ in ROWS:
            s = stats(rows, v, lambda r: r['planner'] == 'mjtrajopt')
            print(f'  {v:16s} {s[0]:6.1f} {s[1]:6.1f} {s[2]:6.1f} (n={s[3]})')


if __name__ == '__main__':
    main()
