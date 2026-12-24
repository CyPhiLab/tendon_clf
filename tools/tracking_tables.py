#!/usr/bin/env python3
"""Paper tables for the trajectory-tracking benchmark (tracking mode, distance from the reference).

  table_tracking.tex           one block per robot: SpiRob (30 committed plans, 16 held out), the Helix (helix9) and the
                               five-fingertip MyoHand (myohand5; 15 references each, 8 held out). Mean / median / worst
                               over references of each reference's mean distance (myohand5: mean over the five tips);
                               baselines at their tuned gains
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
            ('beta200', r'$\beta=200$ (instead of 50)'), ('with-u', r'With input penalty ($w_3>0$)')]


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


# The Helix and the five-fingertip MyoHand (planning/benchmark.py --robot helix9|myohand5 --planners direct --sweep):
# baselines at the gain of their 15-point grid with the lowest average on the tuning references, as summarize.py.
DEMO = [('helix9', 'Helix'), ('myohand5', 'MyoHand')]
BASE_NAMES = ['CLF-QP', 'IC', 'UIC', 'IC-QP']


def demo_rows(robot):
    out = []
    for f in sorted((ROOT / 'results' / 'planning' / robot / 'tracking').glob('*/direct/*/results.json')):
        r = json.loads(f.read_text())['results']
        s, path = f.parts[-4], f.parts[-2]
        for k, v in r.items():
            out.append(dict(variant=k.split(':', 1)[1], set=s, planner='direct', path=path, plan_mean=v['plan_mean'],
                            stop=v.get('stop', '')))
    return out


def tuned_variants(rows):
    """{baseline: chosen grid variant} by the mean over the tuning references."""
    pick = {}
    for b in BASE_NAMES:
        cand = sorted({r['variant'] for r in rows if r['variant'].startswith(b + ' Kp')})
        score = {v: np.mean([r['plan_mean'] for r in rows if r['variant'] == v and r['set'] == 'tuning']) for v in cand}
        pick[b] = min(score, key=score.get)
    return pick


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


def combined_table(spirob_rows, path):
    """Table II: one block per robot, all references and held out, baselines at their tuned gains."""
    labels = dict(ROWS)
    blocks = [('SpiRob', spirob_rows, [(v, labels[v]) for v, _ in ROWS], 30, 16)]
    picks = {}
    for robot, lab in DEMO:
        rows = demo_rows(robot)
        if not rows:
            continue
        pk = tuned_variants(rows)
        picks[lab] = pk
        rows = [dict(r, variant=f"{r['variant'].split(' ')[0]} tuned") if r['variant'] == pk.get(r['variant'].split(' ')[0])
                else r for r in rows]
        n_all = len({r['path'] + r['set'] for r in rows})
        n_held = len({r['path'] for r in rows if r['set'] == 'heldout'})
        blocks.append((lab, rows, [(v, labels[v]) for v, _ in ROWS if v != 'MJPC tracker'], n_all, n_held))
    lines = [r'\begin{table}[t]', r'\centering',
             r'\caption{Trajectory tracking: distance between the tip and the reference (mm), mean, median and worst over '
             r'references of each reference\textquotesingle s mean; on the MyoHand, the mean over the five fingertips. '
             r'SpiRob: 30 plans (15 desired paths, each planned by CEM trajectory optimization and by MJPC), baseline '
             r'gains the best of a 12-point grid on the 14 tuning plans. Helix: smooth paths inside its reachable set '
             r'(minimum-jerk waypoint legs, circle, figure-eight, line, the set points). MyoHand: motions the hand '
             r'itself makes open loop through reachable postures, so the five tip paths are reachable together. Helix '
             r'and MyoHand: 15 references, 7 for tuning; baseline gains the best of a 15-point grid around their '
             r'set-point gains ($K_p\times\{0.25,\dots,4\}$, $K_d\times\{0.5,1,2\}$); CLF-QP solved over the inputs. '
             r'Ours uses Table~\ref{tab:params} throughout. '
             r'On two held-out MyoHand references every QP controller is off by the same amount over the same stretch. '
             r'$^{*}$MJPC as a tracker: not real time (about 0.15$\times$), perfect model, 0.5\,s preview.}',
             r'\label{tab:tracking}', r'\setlength{\tabcolsep}{4pt}', r'\resizebox{\linewidth}{!}{%',
             r'\begin{tabular}{llccc}', r'\toprule',
             r'\textbf{Robot} & \textbf{Controller} & Mean & Median & Worst \\']
    for lab, rows, spec, n_all, n_held in blocks:
        groups = [lambda r: True]                 # every reference (tuning and held out)
        st = {v: [stats(rows, v, g) for g in groups] for v, _ in spec}
        real = [v for v, _ in spec if v != 'MJPC tracker' and all(st[v])]
        best = [tuple(min(st[v][gi][i] for v in real) for i in range(3)) for gi in range(len(groups))]
        lines.append(r'\midrule')
        for i, (v, name) in enumerate(spec):
            first = rf'\multirow{{{len(spec)}}}{{*}}{{\shortstack{{{lab}\\({n_all})}}}}' if i == 0 else ''
            c = []
            for gi in range(len(groups)):
                s_ = st[v][gi]
                c += cells(s_, None if v == 'MJPC tracker' else best[gi]) if s_ else ['--'] * 3
            lines.append(f'{first} & {name} & ' + ' & '.join(c) + r' \\')
            print(f'  {lab:8s} {v:14s}', '  '.join('--' if s_ is None else f'{s_[0]:6.1f} {s_[1]:6.1f} {s_[2]:6.1f} (n={s_[3]})'
                                                  for s_ in st[v]))
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    path.write_text('\n'.join(lines) + '\n')
    print(f'wrote {path}')
    for lab, pk in picks.items():
        print(f'  {lab} tuned baselines: {pk}')


# Variants that do not change ours on a robot ('--'): the MyoHand has a muscle on every joint (no unactuated rows) and
# beta = 0 already; beta200 is SpiRob's previous default.
ABL_NA = {'Helix': {'beta200'}, 'MyoHand': {'full-id', 'beta0', 'beta200'}}


def ablation_table(path):
    """Tracking ablation: one column group per robot, mean / median / worst over all references."""
    robots = [('SpiRob', ABL)] + [(lab, ROOT / 'results' / 'planning' / r / 'ablation' / 'results.jsonl') for r, lab in DEMO]
    robots = [(lab, f) for lab, f in robots if f.exists()]
    data = {lab: [json.loads(l) for l in f.read_text().splitlines()] for lab, f in robots}
    n = {lab: len({(r['set'], r['planner'], r['path']) for r in rows}) for lab, rows in data.items()}
    lines = [r'\begin{table}[t]', r'\centering',
             r'\caption{Ablation of Soft ID-CLF-QP on trajectory tracking: distance from the reference (mm), mean / median '
             r'/ worst over all references (as Table~\ref{tab:tracking}), with one ingredient changed; all other weights '
             r'as in Table~\ref{tab:params}. --: the variant does not change the controller on this robot (the MyoHand '
             r'has a muscle on every joint and $\beta=0$). $w_3>0$ restores the earlier tuned input penalty (SpiRob '
             r'1.5, Helix 0.2, MyoHand 1.5). Helix and MyoHand runs more than 25\,cm off for 1\,s are '
             r'stopped and scored at 25\,cm.}',
             r'\label{tab:tracking_ablation}', r'\setlength{\tabcolsep}{3pt}', r'\resizebox{\linewidth}{!}{%',
             r'\begin{tabular}{l' + 'c' * len(robots) + '}', r'\toprule',
             r'\textbf{Variant} & ' + ' & '.join(rf'\textbf{{{lab}}} ({n[lab]})' for lab, _ in robots) + r' \\',
             r'\midrule']
    for v, name in ABL_ROWS:
        cells = []
        for lab, _ in robots:
            st = stats(data[lab], v, lambda r: True)
            if v in ABL_NA.get(lab, ()) or st is None:
                cells.append('--')
            else:
                cells.append(f'{st[0]:.1f} / {st[1]:.1f} / {st[2]:.1f}')
            print(f'  {lab:8s} {v:10s} ' + ('--' if st is None or v in ABL_NA.get(lab, ()) else
                                           f'{st[0]:6.1f} {st[1]:6.1f} {st[2]:6.1f} (n={st[3]})'))
        lines.append(f'{name} & ' + ' & '.join(cells) + r' \\')
        if v == 'ours':
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    path.write_text('\n'.join(lines) + '\n')
    print(f'wrote {path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    rows = tracking_rows()
    combined_table(rows, FIG / 'table_tracking.tex')
    ablation_table(FIG / 'table_tracking_ablation.tex')
    if a.check:
        print('\npaper Table II check (15 mjtrajopt plans): mean median worst')
        for v, _ in ROWS:
            s = stats(rows, v, lambda r: r['planner'] == 'mjtrajopt')
            print(f'  {v:16s} {s[0]:6.1f} {s[1]:6.1f} {s[2]:6.1f} (n={s[3]})')


if __name__ == '__main__':
    main()
