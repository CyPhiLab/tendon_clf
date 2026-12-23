"""Summarize a planning-benchmark run (planning/benchmark.py output) as markdown tables.

1. If the sweeps were run (benchmark.py --sweep), each baseline's gains and ID-CLF-QP's beta are chosen by average
   distance from the plan over the TUNING plans, and the per-config averages are listed.
2. For each plan set (tuning, heldout): mean distance from the plan (mm) per controller and plan (cells:
   mjtrajopt plan / MJPC plan), with averages, worst plan and average error against the desired paths.

Usage (repo root): uv run python planning/summarize.py [RUN_DIR] [--robot NAME] [--md OUT.md]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from planning.layout import robot_dir  # noqa: E402
from planning.track_plan import BASELINES, TUNED as TUNED_ALL  # noqa: E402

PLANNERS = ['mjtrajopt', 'mjpc', 'direct']   # 'direct' = the desired path itself (make_direct.py)


def load(run):
    """{(set, planner, path): {variant: metrics}} and {(set, planner, path): plan_self metrics} (track mode only)."""
    res, plan_self = {}, {}
    for f in sorted(Path(run).glob('*/*/*/results.json')):
        s, pl, p = f.parts[-4], f.parts[-3], f.parts[-2]
        d = json.load(open(f))
        res[(s, pl, p)] = {k.split(':', 1)[1]: v for k, v in d['results'].items() if k.startswith('track:')}
        plan_self[(s, pl, p)] = d['plan_self']
    return res, plan_self


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', nargs='?', default=None, help='default: <robot dir>/tracking')
    ap.add_argument('--robot', default='spirob_horz')
    ap.add_argument('--planners', nargs='*', default=None, help='only these planners (e.g. direct)')
    ap.add_argument('--md', default=None)
    a = ap.parse_args()
    a.run = a.run or str(robot_dir(a.robot) / 'tracking')
    TUNED = TUNED_ALL.get(a.robot, {})
    res, plan_self = load(a.run)
    if a.planners:
        res = {k: v for k, v in res.items() if k[1] in a.planners}
        plan_self = {k: v for k, v in plan_self.items() if k[1] in a.planners}
    global PLANNERS
    PLANNERS = [p for p in PLANNERS if any(k[1] == p for k in res)]
    if not res:
        sys.exit(f'no results.json under {a.run}')
    lines = []
    # 1. baseline gains chosen on the tuning set
    tuning = [k for k in res if k[0] == 'tuning']
    chosen = dict(TUNED)
    grid_rows = []
    betas = {}
    for v in {v for k in tuning for v in res[k] if v.startswith('ID-CLF-QP ') and 'beta' in v}:   # beta grid + gain grid at a beta
        vals = [res[k][v]['plan_mean'] for k in tuning if v in res[k]]
        if len(vals) == len(tuning):
            betas[v] = np.mean(vals)
    best_beta = min(betas, key=betas.get) if len(betas) > 1 else None
    if best_beta:
        grid_rows.append('| ID-CLF-QP | ' + ', '.join(f'{k[len("ID-CLF-QP "):]}: {1e3 * v:.1f}' for k, v in sorted(betas.items(), key=lambda kv: kv[1]))
                         + f' | **{best_beta[len("ID-CLF-QP "):]}** |')
    for b in BASELINES:
        cfg = {}
        for v in {v for k in tuning for v in res[k] if v.startswith(b + ' Kp')}:
            vals = [res[k][v]['plan_mean'] for k in tuning if v in res[k]]
            if len(vals) == len(tuning):
                cfg[v] = np.mean(vals)
        if cfg:
            best = min(cfg, key=cfg.get)
            chosen[b] = best[len(b) + 1:]
            grid_rows.append(f'| {b} | ' + ', '.join(f'{k[len(b) + 1:]}: {1e3 * v:.1f}' for k, v in sorted(cfg.items(), key=lambda kv: kv[1]))
                             + f' | **{chosen[b]}** |')
    if grid_rows:
        lines += [f'\n### Gains (baselines) and beta (ID-CLF-QP) chosen on the tuning set ({len(tuning)} plans): average distance from plan (mm)\n',
                  '| Controller | Configs, best first | Chosen |', '|---|---|---|'] + grid_rows
        if TUNED and any(chosen.get(b) != TUNED.get(b) for b in BASELINES):
            lines.append(f'\nNote: chosen gains differ from planning/track_plan.py TUNED = {TUNED}.')
    # 2. per-set tables
    for s in ('tuning', 'heldout'):
        keys = sorted({k for k in res if k[0] == s}, key=lambda k: k[2])
        paths = sorted({k[2] for k in keys}, key=lambda p: (not p.startswith('wp'), p))
        if not paths:
            continue
        if a.robot == 'spirob_horz':
            show = [('ID-CLF-QP', 'Ours: ID-CLF-QP (beta 50, default)'), ('ID-CLF-QP beta200', 'Ours: ID-CLF-QP, beta 200 (previous default)')]
        else:
            show = [('ID-CLF-QP', 'Ours: ID-CLF-QP (repo default beta)')]
        if best_beta:
            show.append((best_beta, f'Ours: ID-CLF-QP (tuned: {best_beta[len("ID-CLF-QP "):]})'))
        for b in BASELINES:
            show.append((b, f'{b} (default gains)'))
            if b not in chosen:
                continue
            v = f'{b} {chosen[b]}'
            if any(v in res[k] for k in keys):
                show.append((v, f'{b} (tuned: {chosen[b]})'))
            elif TUNED and any(f'{b} tuned' in res[k] for k in keys):
                show.append((f'{b} tuned', f'{b} (tuned: {TUNED[b]})'))
        show.append(('MJPC tracker', 'MJPC tracker (tuned; perfect model + preview, ~0.15x real time)'))   # planning/mjpc_track.py
        lines += [f'\n### {s.capitalize()} set: mean distance from the planned tip path (mm), cells = ' + ' / '.join(PLANNERS) + '\n',
                  '| Controller | ' + ' | '.join(paths) + ' | **Avg** | Worst | Avg vs desired |', '|---|' + '---|' * (len(paths) + 3)]
        for v, label in show:
            cells, vals, des = [], [], []
            for p in paths:
                c = []
                for pl in PLANNERS:
                    r = res.get((s, pl, p), {}).get(v)
                    c.append('–' if r is None else f"{1e3 * r['plan_mean']:.1f}")
                    if r is not None:
                        vals.append(r['plan_mean']); des.append(r['desired_mean'])
                cells.append(' / '.join(c))
            if vals:
                lines.append(f'| {label} | ' + ' | '.join(cells) + f' | **{1e3 * np.mean(vals):.1f}** | {1e3 * max(vals):.1f} | {1e3 * np.mean(des):.1f} |')
        cells = [' / '.join(f"{1e3 * plan_self[(s, pl, p)]['desired_mean']:.1f}" if (s, pl, p) in plan_self else '–' for pl in PLANNERS)
                 for p in paths]
        lines.append('| *(plan itself vs desired path)* | ' + ' | '.join(cells) + ' | | | |')
    txt = '\n'.join(lines)
    print(txt)
    if a.md:
        Path(a.md).write_text(txt + '\n')


if __name__ == '__main__':
    main()
