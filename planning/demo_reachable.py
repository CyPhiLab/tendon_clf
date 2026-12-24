"""Quasi-static reachable set of a demo robot (helix9, myohand) on its demo plant: tip positions where the robot comes
to rest under constant inputs, from the demo's settled start. Same recipe as the paper's reach targets
(helix9/suite.py --make-targets, ~/scratch/tendon_clf/myohand/reach.py), with more candidates and every settled point
kept, so gen_paths.py can draw waypoints and place shapes in it.

  helix9   1-3 random cables pulled at 0.2-1.9 (ctrl -0.2 .. -1.9), held 12 s; settled = tip speed < 0.5 mm/s
  myohand  1-4 random muscles at excitation 0.1-1.0, held 4 s; settled = tip speed < 1 mm/s

Writes <robot dir>/reachable.npz (tips, u, start). gen_paths.py uses it in place of robot-generated paths.

Usage (repo root): uv run python -u planning/demo_reachable.py --robot helix9 [--n 400] [--workers 8]
"""
import argparse
import contextlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from planning.layout import robot_dir  # noqa: E402

RECIPE = {'helix9': dict(k=(1, 3), mag=(0.2, 1.9), sign=-1.0, hold=12.0, vtol=5e-4),
          'myohand': dict(k=(1, 4), mag=(0.1, 1.0), sign=1.0, hold=4.0, vtol=1e-3)}
_HX = {}


def settle(args):
    robot, u = args
    with contextlib.suppress(OSError):
        os.nice(10)
    import mujoco
    from planning.robot_mjtrajopt import demo_plant
    if robot not in _HX:
        hx = demo_plant(robot)
        _HX[robot] = (hx, hx.d.qpos.copy(), hx.d.qvel.copy(), hx.d.act.copy())
    hx, q0, v0, a0 = _HX[robot]
    m, d = hx.m, hx.d
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:], d.act[:] = q0, v0, a0
    d.ctrl[:] = u
    for _ in range(round(RECIPE[robot]['hold'] / hx.dt)):
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    jp = np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jp, None, hx.site)
    speed = float(np.linalg.norm(jp @ d.qvel))
    ok = np.all(np.isfinite(d.qpos)) and speed < RECIPE[robot]['vtol']
    return (d.site_xpos[hx.site].copy() if ok else None), speed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--robot', required=True, choices=sorted(RECIPE))
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    rc = RECIPE[a.robot]
    from planning.robot_mjtrajopt import start_tip
    nu = {'helix9': 9, 'myohand': 39}[a.robot]
    rng = np.random.default_rng(a.seed)
    U = np.zeros((a.n, nu))
    for i in range(a.n):
        k = rng.integers(rc['k'][0], rc['k'][1] + 1)
        U[i, rng.choice(nu, k, replace=False)] = rc['sign'] * rng.uniform(*rc['mag'], k)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(settle, [(a.robot, u) for u in U], chunksize=4))
    keep = [i for i, (x, _) in enumerate(res) if x is not None]
    tips = np.array([res[i][0] for i in keep])
    x0 = start_tip(a.robot)
    out = robot_dir(a.robot) / 'reachable.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, tips=tips, u=U[keep], start=x0)
    dist = np.linalg.norm(tips - x0, axis=1)
    print(f'{a.robot}: {len(keep)}/{a.n} settled in {time.time() - t0:.0f} s; distance from start median '
          f'{1e3 * np.median(dist):.0f} mm, max {1e3 * dist.max():.0f} mm; extent (mm) '
          f'{np.round(1e3 * (tips.max(0) - tips.min(0))).astype(int)} -> {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
