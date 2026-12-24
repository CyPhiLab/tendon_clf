"""Desired tip paths for the planning benchmark (the planners turn each into a feasible trajectory).

Kinds (all start at the rest pose, settle 1 s, move with minimum-jerk legs at hand speed like an operator's drag):
  wp<seed>  random waypoints: 5 goals drawn from robot-generated tip positions (results/refpaths), STEP_RANGE apart,
            legs at SPEED m/s (at least MIN_LEG s), HOLD s at each goal;
  circle / fig8 / line : shapes in the locally reachable plane (PCA of reachable tip positions near the centre),
            reached by one leg from rest and traced for SHAPE_S s;
  paper     the robot's paper set points (sequence_targets.py) in sequence, same legs and holds.
Reachable points come from the robot-generated paths, or from <robot dir>/reachable.npz (planning/reachable.py:
settled tips under constant inputs) when it exists, as for helix, whose open-loop paths pass through unholdable places.
Sizes are SpiRob's (3-19 cm steps at 8 cm/s, 4-5 cm shapes); other robots scale steps, speed and shapes by their
workspace size (median distance of reachable tip positions from rest) relative to SpiRob's, and take their shape centres
from their reachable positions. SpiRob's outputs are unchanged.
Writes <name>.npz (robot, t, xd at DT, kind, goals) under --out (default planning/layout.py: <robot dir>/paths/{tuning,heldout}).
Usage (repo root): uv run python planning/gen_paths.py [--robot spirob_horz|tendon|helix] [--seeds 0 1 2] [--heldout]
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from planning.layout import robot_dir  # noqa: E402
DT, SETTLE, SPEED, MIN_LEG, HOLD = 0.01, 1.0, 0.08, 1.5, 3.0
STEP_RANGE = (0.03, 0.19)
CENTER = np.array([0.074, 0.205, 0.102])      # a pose the controllers converged to in the drag recording
CENTER_H = np.array([-0.073, 0.204, 0.102])   # another one (held-out shapes)
SHAPE_S, RADIUS, LINE_HALF, NEAR = 16.0, 0.04, 0.05, 0.06
START = np.array([0.000135, 0.3405, 0.0263])   # spirob_horz rest tip


def reachable_points(robot='spirob_horz'):
    q = robot_dir(robot) / 'reachable.npz'   # quasi-static reachable set (planning/reachable.py), when present
    if robot != 'spirob_horz' and q.exists():
        return np.load(q)['tips']
    pts = [np.load(f)['x'] for f in sorted(glob.glob(str(ROOT / f'results/refpaths/{robot}_s*_20s.npz')))]
    if not pts:
        raise SystemExit(f'no results/refpaths/{robot}_s*_20s.npz: make them with tools/refpaths.py --robots {robot}')
    return np.vstack(pts)[::10]


def configure(robot):
    """Set the module's sizes, start and centres for `robot` (no-op for spirob_horz). Returns the scale factor."""
    global SPEED, STEP_RANGE, CENTER, CENTER_H, RADIUS, LINE_HALF, NEAR, START
    if robot == 'spirob_horz':
        return 1.0
    P, Ps = reachable_points(robot), reachable_points('spirob_horz')
    from planning.robot_mjtrajopt import DEMO_ROBOTS, START_SETTLE, start_tip
    if robot in START_SETTLE or robot in DEMO_ROBOTS:   # benchmark starts from the settled pose
        start = start_tip(robot)
    else:
        start = np.load(sorted(glob.glob(str(ROOT / f'results/refpaths/{robot}_s*_20s.npz')))[0])['x'][0]
    k = float(np.median(np.linalg.norm(P - start, axis=1)) / np.median(np.linalg.norm(Ps - Ps[0], axis=1)))
    SPEED, STEP_RANGE = SPEED * k, (STEP_RANGE[0] * k, STEP_RANGE[1] * k)
    RADIUS, LINE_HALF, NEAR, START = RADIUS * k, LINE_HALF * k, NEAR * k, start
    snap = lambda p: P[np.argmin(np.linalg.norm(P - p, axis=1))]  # noqa: E731
    med = np.median(P, axis=0)
    CENTER = snap(med)
    _, _, Vt = np.linalg.svd(P - P.mean(0))
    CENTER_H = snap(med + 0.25 * np.median(np.linalg.norm(P - start, axis=1)) * Vt[0])
    return k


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


def shape(kind, P, center=None, radius=None):
    center = CENTER if center is None else center
    radius = RADIUS if radius is None else radius
    near = P[np.linalg.norm(P - center, axis=1) < NEAR]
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
    ap.add_argument('--robot', default='spirob_horz')
    ap.add_argument('--seeds', nargs='*', type=int, default=[0, 1, 2])
    ap.add_argument('--out', default=None)
    ap.add_argument('--heldout', action='store_true',
                    help='held-out test set: waypoint seeds 3-8 and two shapes at a different centre/size, no paper path')
    a = ap.parse_args()
    if a.heldout and a.seeds == [0, 1, 2]:
        a.seeds = [3, 4, 5, 6, 7, 8]
    a.out = a.out or str(robot_dir(a.robot) / 'paths' / ('heldout' if a.heldout else 'tuning'))
    k = configure(a.robot)
    print(f'{a.robot}: scale {k:.2f} vs SpiRob; steps {1e3 * STEP_RANGE[0]:.0f}-{1e3 * STEP_RANGE[1]:.0f} mm at {1e3 * SPEED:.0f} mm/s, '
          f'shape radius {1e3 * RADIUS:.0f} mm, centres {np.round(CENTER, 3)} / {np.round(CENTER_H, 3)}')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    P = reachable_points(a.robot)
    items = {}
    for s in a.seeds:
        g = waypoints(s, P)
        items[f'wp{s}'] = (*legs_path(g), 'waypoints', g)
    if a.heldout:   # another pose the controllers converged to in the drag recording, different sizes
        for name, kind, r in (('circle_h', 'circle', 0.75 * RADIUS), ('fig8_h', 'fig8', 1.25 * RADIUS)):
            t, xd, g = shape(kind, P, center=CENTER_H, radius=r)
            items[name] = (t, xd, 'shape', g[None])
    else:
        for kind in ('circle', 'fig8', 'line'):
            t, xd, g = shape(kind, P)
            items[kind] = (t, xd, 'shape', g[None])
        from sequence_targets import SEQUENCE_TARGETS
        g = np.array(SEQUENCE_TARGETS[a.robot], float)
        items['paper'] = (*legs_path(g), 'setpoints', g)
    for name, (t, xd, kind, goals) in items.items():
        np.savez(out / f'{name}.npz', robot=a.robot, t=t, xd=xd, kind=kind, goals=goals)
        steps = np.linalg.norm(np.diff(np.vstack([START, goals]), axis=0), axis=1)
        print(f'{name:7s} {kind:9s} {t[-1]:5.1f} s  goals {len(goals)}  steps (mm) {np.round(1e3 * steps).astype(int).tolist()}'
              f'  range x [{xd[:, 0].min():+.3f},{xd[:, 0].max():+.3f}] y [{xd[:, 1].min():.3f},{xd[:, 1].max():.3f}] z [{xd[:, 2].min():.3f},{xd[:, 2].max():.3f}]')


if __name__ == '__main__':
    main()
