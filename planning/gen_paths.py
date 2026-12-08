"""Desired tip paths for the planning benchmark (the planners turn each into a feasible trajectory).

Kinds (all start at the rest pose, settle 1 s, move with minimum-jerk legs at hand speed like an operator's drag):
  wp<seed>  random waypoints: 5 goals drawn from robot-generated tip positions (results/refpaths), 3-19 cm apart,
            legs at SPEED m/s (at least MIN_LEG s), HOLD s at each goal;
  circle / fig8 / line : shapes in the locally reachable plane (PCA of reachable tip positions near CENTER),
            reached by one leg from rest and traced for SHAPE_S s;
  paper     the paper's SpiRob set points P1-P4 in sequence, same legs and holds.
Writes <name>.npz (t, xd at DT, kind, goals) under --out (default results/planning/paths/{tuning,heldout}).
Usage (repo root): uv run python planning/gen_paths.py [--seeds 0 1 2] [--heldout]
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DT, SETTLE, SPEED, MIN_LEG, HOLD = 0.01, 1.0, 0.08, 1.5, 3.0
STEP_RANGE = (0.03, 0.19)
CENTER = np.array([0.074, 0.205, 0.102])      # a pose the controllers converged to in the drag recording
SHAPE_S, RADIUS, LINE_HALF = 16.0, 0.04, 0.05
START = np.array([0.000135, 0.3405, 0.0263])   # spirob_horz rest tip


def reachable_points():
    pts = [np.load(f)['x'] for f in sorted(glob.glob(str(ROOT / 'results/refpaths/spirob_horz_s*_20s.npz')))]
    return np.vstack(pts)[::10]


def minjerk(a, b, tau):
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    return a + (b - a) * s[:, None]


def legs_path(goals):
    """Rest, then a min-jerk leg to each goal followed by a hold."""
    segs = [np.repeat(START[None], int(SETTLE / DT), 0)]
    a = START
    for g in goals:
        dur = max(MIN_LEG, np.linalg.norm(g - a) / SPEED)
        n = int(round(dur / DT))
        segs += [minjerk(a, g, np.arange(1, n + 1) / n), np.repeat(g[None], int(HOLD / DT), 0)]
        a = g
    xd = np.vstack(segs)
    return np.arange(len(xd)) * DT, xd


def waypoints(seed, P):
    rng = np.random.default_rng([seed, 11])
    goals, a = [], START
    for _ in range(5):
        d = np.linalg.norm(P - a, axis=1)
        cand = np.flatnonzero((d >= STEP_RANGE[0]) & (d <= STEP_RANGE[1]))
        g = P[rng.choice(cand)]
        goals.append(g)
        a = g
    return np.array(goals)


def shape(kind, P, center=CENTER, radius=RADIUS):
    near = P[np.linalg.norm(P - center, axis=1) < 0.06]
    _, _, Vt = np.linalg.svd(near - near.mean(0))
    e1, e2 = Vt[0], Vt[1]
    ts = np.arange(0, SHAPE_S, DT)
    w = 2 * np.pi / 8.0                      # 8 s per loop
    if kind == 'circle':
        c = np.stack([np.sin(w * ts), 1 - np.cos(w * ts)], 1) * radius
    elif kind == 'fig8':
        c = np.stack([np.sin(w * ts), np.sin(2 * w * ts) / 2], 1) * radius
    else:  # line: back and forth along e1
        c = np.stack([LINE_HALF * np.sin(w * ts), 0 * ts], 1)
    cur = center + c[:, :1] * e1 + c[:, 1:] * e2
    t_lead, x_lead = legs_path([cur[0]])
    xd = np.vstack([x_lead, cur[1:]])
    return np.arange(len(xd)) * DT, xd, cur[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='*', type=int, default=[0, 1, 2])
    ap.add_argument('--out', default=None)
    ap.add_argument('--heldout', action='store_true',
                    help='held-out test set: waypoint seeds 3-8 and two shapes at a different centre/size, no paper path')
    a = ap.parse_args()
    if a.heldout and a.seeds == [0, 1, 2]:
        a.seeds = [3, 4, 5, 6, 7, 8]
    a.out = a.out or str(ROOT / 'results' / 'planning' / 'paths' / ('heldout' if a.heldout else 'tuning'))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    P = reachable_points()
    items = {}
    for s in a.seeds:
        g = waypoints(s, P)
        items[f'wp{s}'] = (*legs_path(g), 'waypoints', g)
    if a.heldout:   # another pose the controllers converged to in the drag recording, different sizes
        c2 = np.array([-0.073, 0.204, 0.102])
        for name, k, r in (('circle_h', 'circle', 0.03), ('fig8_h', 'fig8', 0.05)):
            t, xd, g = shape(k, P, center=c2, radius=r)
            items[name] = (t, xd, 'shape', g[None])
    else:
        for k in ('circle', 'fig8', 'line'):
            t, xd, g = shape(k, P)
            items[k] = (t, xd, 'shape', g[None])
        from sequence_targets import SEQUENCE_TARGETS
        g = np.array(SEQUENCE_TARGETS['spirob_horz'], float)
        items['paper'] = (*legs_path(g), 'setpoints', g)
    for name, (t, xd, kind, goals) in items.items():
        np.savez(out / f'{name}.npz', t=t, xd=xd, kind=kind, goals=goals)
        steps = np.linalg.norm(np.diff(np.vstack([START, goals]), axis=0), axis=1)
        print(f'{name:7s} {kind:9s} {t[-1]:5.1f} s  goals {len(goals)}  steps (mm) {np.round(1e3 * steps).astype(int).tolist()}'
              f'  range x [{xd[:, 0].min():+.3f},{xd[:, 0].max():+.3f}] y [{xd[:, 1].min():.3f},{xd[:, 1].max():.3f}] z [{xd[:, 2].min():.3f},{xd[:, 2].max():.3f}]')


if __name__ == '__main__':
    main()
