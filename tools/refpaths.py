"""Robot-generated reference paths: smooth random inputs drive the open-loop robot from its usual initial state,
and the tracked point's path becomes the reference every controller tracks. Reachable and dynamically feasible by
construction; no controller, solver or reference region is involved in making it.

Input signal: knots every KNOT s, uniform in the input budget (INPUT_FRACTION of each actuator's limit), joined by
monotone (PCHIP) interpolation so it never leaves the budget; it starts at the allowed input nearest zero, so the
reference starts at rest. Controllers see the reference as a moving set point (position only, like a drag).

Usage (repo root): uv run python -u tools/refpaths.py [--robots ...] [--seeds 0 1 2] [--duration 20] [--out DIR]
"""
import argparse
import contextlib
import io
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

CONTROLLERS = [('id_clf_qp', 'Ours'), ('impedance', 'IC'), ('uosc', 'UIC'), ('impedance_QP', 'IC-QP'),
               ('clf_qp', 'CLF-QP')]
ROBOTS = ['tendon', 'helix', 'spirob_horz', 'myofinger']   # append only: the index seeds each robot's paths
KNOT = 2.5          # s between input knots
WARMUP = 1.0        # s at the start left out of the error statistics
REF_DIR = ROOT / 'results' / 'refpaths'


def make_reference(robot, seed, duration):
    """Open-loop rollout under a smooth random input; returns dict(t, x, u)."""
    from scipy.interpolate import PchipInterpolator
    import mujoco
    import sampled_setpoints as S
    sim = S.Sim(robot)
    rng = np.random.default_rng([seed, ROBOTS.index(robot)])
    n_knots = int(np.ceil(duration / KNOT)) + 1
    u_min = np.clip(0.0, sim.ulo, sim.uhi)
    knots = np.vstack([u_min] + [rng.uniform(sim.ulo, sim.uhi) for _ in range(n_knots - 1)])
    signal = PchipInterpolator(KNOT * np.arange(n_knots), knots, axis=0)
    m, d = sim.m, sim.d
    sim._rest(sim.q0, u_min)
    n = round(duration / m.opt.timestep)
    t, x, u = np.empty(n + 1), np.empty((n + 1, 3)), np.empty((n + 1, len(u_min)))
    t[0], x[0], u[0] = 0.0, sim.tracked(), u_min
    for i in range(1, n + 1):
        ui = np.clip(signal(d.time), sim.ulo, sim.uhi)
        sim.robot.apply_control_input(ui)
        mujoco.mj_step(m, d)
        t[i], x[i], u[i] = d.time, sim.tracked(), ui
    return dict(t=t, x=x, u=u, start=sim.start)


def reference(robot, seed, duration):
    path = REF_DIR / f'{robot}_s{seed}_{duration:g}s.npz'
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **make_reference(robot, seed, duration))
    return dict(np.load(path))


def trial(args):
    robot_name, control, seed, duration = args
    with contextlib.suppress(OSError):
        os.nice(10)
    import warnings
    warnings.filterwarnings('ignore')
    os.chdir(ROOT)
    import robot as robot_mod
    import utils
    ref = reference(robot_name, seed, duration)
    if not hasattr(robot_mod.Robot, '_orig_init'):
        robot_mod.Robot._orig_init = robot_mod.Robot.__init__

        def init(self, *a, **k):
            robot_mod.Robot._orig_init(self, *a, **k)
            robot_mod._LATEST = self
        robot_mod.Robot.__init__ = init

    def set_target(target_pos, model_name):   # the reference at the current simulation time
        tt = robot_mod._LATEST.data.time
        return np.array([np.interp(tt, ref['t'], ref['x'][:, j]) for j in range(3)])
    utils.set_target = set_target
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            logs = utils.simulate_model(headless=True, control_scheme=control, experiment='set',
                                        target_pos=ref['x'][0], model_name=robot_name, sim_duration=duration)
            stopped = ''
        except utils.SimulationDiverged as err:
            logs, stopped = err.logs, f'stopped at {err.time:.1f} s'
    t = logs['sim_time']
    e = np.linalg.norm(logs['x'] - logs['xd'], axis=1)
    w = t >= WARMUP
    if stopped or not w.any():
        return dict(stopped=stopped or 'too short', mean=np.nan, median=np.nan, p90=np.nan, within=0.0)
    return dict(stopped='', mean=float(e[w].mean()), median=float(np.median(e[w])),
                p90=float(np.percentile(e[w], 90)), within=float(np.mean(e[w] < 0.02)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--robots', nargs='*', default=ROBOTS)
    ap.add_argument('--seeds', nargs='*', type=int, default=[0, 1, 2])
    ap.add_argument('--duration', type=float, default=20.0)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    for r in a.robots:   # make (or load) the references first, and describe them
        for s in a.seeds:
            ref = reference(r, s, a.duration)
            span = ref['x'].max(0) - ref['x'].min(0)
            far = np.linalg.norm(ref['x'] - ref['x'][0], axis=1).max()
            speed = np.linalg.norm(np.diff(ref['x'], axis=0), axis=1).sum() / a.duration
            print(f'reference {r:11s} seed {s}: span {np.round(1e3 * span).astype(int)} mm, farthest from start '
                  f'{1e3 * far:.0f} mm, mean speed {1e3 * speed:.0f} mm/s', flush=True)
    print(f'references ready ({time.time() - t0:.0f} s)', flush=True)
    jobs = [(r, c, s, a.duration) for s in a.seeds for r in a.robots for c, _ in CONTROLLERS]   # interleaved
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(trial, j): j for j in jobs}
        for n, f in enumerate(as_completed(futs)):
            r, c, s, _ = futs[f]
            res[(r, c, s)] = v = f.result()
            print(f'  [{n + 1:2d}/{len(jobs)} {time.time() - t0:4.0f} s] {r:11s} seed {s} {dict(CONTROLLERS)[c]:7s} '
                  + (v['stopped'] if v['stopped'] else
                     f'mean {1e3 * v["mean"]:6.1f}  median {1e3 * v["median"]:6.1f}  p90 {1e3 * v["p90"]:6.1f} mm  '
                     f'within 20 mm {100 * v["within"]:3.0f}% of the time'), flush=True)
    print('\nmean tracking error (mm) per path, and time within 20 mm:')
    for r in a.robots:
        print(f' {r}')
        for c, lab in CONTROLLERS:
            vals = [res[(r, c, s)] for s in a.seeds]
            cells = ['  stopped ' if v['stopped'] else f'{1e3 * v["mean"]:6.1f} ({100 * v["within"]:3.0f}%)' for v in vals]
            means = [v['mean'] for v in vals if not v['stopped']]
            print(f'   {lab:7s} ' + '  '.join(cells) + f'   | average {1e3 * np.mean(means):6.1f} mm' if means else '')


if __name__ == '__main__':
    main()
