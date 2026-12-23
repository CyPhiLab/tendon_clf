"""Quasi-static reachable set: tip positions the robot comes to REST at under constant inputs. For robots whose
open-loop motion is chaotic (helix), robot-generated paths (tools/refpaths.py) pass through places the robot can never
hold, so desired paths built from them ask for the impossible. This samples constant inputs uniformly within the input
budget (tools/sampled_setpoints.py: INPUT_FRACTION of each limit), holds each from the robot's initial state until the
tracked point settles (SETTLE_TOL for SETTLE_WINDOW, at most SETTLE_MAX s) and keeps the settled ones.
gen_paths.py uses <robot dir>/reachable.npz, when present, instead of the robot-generated paths.

Usage (repo root): uv run python -u planning/reachable.py --robot helix [--n 400] [--workers 8]
"""
import argparse
import contextlib
import io
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
_SIM = {}


def settle(args):
    robot, u = args
    with contextlib.suppress(OSError):
        os.nice(10)
    os.chdir(ROOT)
    import sampled_setpoints as S
    if robot not in _SIM:
        with contextlib.redirect_stdout(io.StringIO()):
            _SIM[robot] = S.Sim(robot)
    q, x, secs = _SIM[robot].settle(np.asarray(u))
    return (None if q is None else x), secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--robot', required=True)
    ap.add_argument('--n', type=int, default=400)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    import sampled_setpoints as S
    from planning.layout import robot_dir
    with contextlib.redirect_stdout(io.StringIO()):
        sim = S.Sim(a.robot)
    rng = np.random.default_rng([a.seed, 23])
    U = rng.uniform(sim.ulo, sim.uhi, (a.n, len(sim.ulo)))
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(settle, [(a.robot, u) for u in U], chunksize=4))
    ok = np.array([x is not None for x, _ in res])
    X = np.array([x for x, _ in res if x is not None])
    secs = np.array([s for _, s in res])
    out = robot_dir(a.robot) / 'reachable.npz'
    np.savez(out, tips=X, inputs=U[ok], settle_s=secs[ok], n_tried=a.n, input_lo=sim.ulo, input_hi=sim.uhi,
             settle_tol=S.SETTLE_TOL, settle_max=S.SETTLE_MAX)
    print(f'{a.robot}: {ok.sum()}/{a.n} settled in {time.time() - t0:.0f} s (median settle {np.median(secs[ok]):.1f} s); '
          f'tips span {np.round(1e3 * (X.max(0) - X.min(0))).astype(int)} mm, min {np.round(X.min(0), 3)}, max {np.round(X.max(0), 3)} -> {out}')


if __name__ == '__main__':
    main()
