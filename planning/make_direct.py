"""Direct references: track the desired paths themselves (no planner). Each desired path (gen_paths.py: minimum-jerk
legs between waypoints drawn from the robot's reachable tip positions, holds, smooth shapes) is written in plan format
under <robot dir>/plans/<set>/direct/<path>.npz, so track_plan.py / benchmark.py run on it like on a plan:
x_plan = xd, v_plan / a_plan by differentiation, qpos = the benchmark start configuration (robot_mjtrajopt.make's x0).
Unlike planned trajectories, these are not guaranteed feasible; they stay inside the reachable volume and move smoothly.

Usage (repo root): uv run python planning/make_direct.py --robot helix [--sets tuning heldout]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from planning.layout import robot_dir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--robot', required=True)
    ap.add_argument('--sets', nargs='*', default=['tuning', 'heldout'])
    a = ap.parse_args()
    from planning.robot_mjtrajopt import make
    system, controls, x0 = make(a.robot)
    q0 = x0[1:1 + system.model.nq]
    for s in a.sets:
        out = robot_dir(a.robot) / 'plans' / s / 'direct'
        out.mkdir(parents=True, exist_ok=True)
        for f in sorted((robot_dir(a.robot) / 'paths' / s).glob('*.npz')):
            z = np.load(f)
            t, xd = z['t'] - z['t'][0], z['xd']
            v = np.gradient(xd, t, axis=0)
            acc = np.gradient(v, t, axis=0)
            np.savez(out / f.name, robot=a.robot, planner='direct', t=t, x_plan=xd, v_plan=v, a_plan=acc, xd=xd,
                     qpos=q0[None], control_dt=float(t[1] - t[0]))
            sp = np.linalg.norm(v, axis=1)
            print(f'{s}/{f.stem}: {t[-1]:.1f} s, speed max {sp.max():.3f} m/s, accel max {np.linalg.norm(acc, axis=1).max():.2f} m/s^2')


if __name__ == '__main__':
    main()
