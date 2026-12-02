"""Set-point sequence runs for the video: 3 robots x 5 controllers, with qpos logged every step.

Each run is cached as cache/sims/<robot>_<control>.npz. A run that diverges or whose controller fails
is kept up to that point, with `stopped_at` (simulated s) and `reason`.
"""

import contextlib
import io
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

from sequence_targets import SEQUENCE_HOLD_SECONDS, SEQUENCE_TARGETS  # noqa: E402
from sequence_benchmark import CONV_ERR, CONV_RATE, SS_WINDOW  # noqa: E402  (the paper's criterion)

ROBOTS = [('tendon', 'Finger'), ('helix', 'Helix'), ('spirob_horz', 'SpiRob')]
CONTROLLERS = [('id_clf_qp', 'Soft ID-CLF-QP (ours)'), ('impedance', 'IC'), ('uosc', 'UIC'),
               ('impedance_QP', 'IC-QP'), ('clf_qp', 'CLF-QP')]


def run_path(cache, robot, control):
    return Path(cache) / 'sims' / f'{robot}_{control}.npz'


def run_one(robot, control, out):
    """Run one sequence (in a worker process) and save it; returns (robot, control, message)."""
    os.chdir(ROOT)  # simulate_model reads camera views and models by relative path
    with contextlib.suppress(OSError):
        os.nice(10)
    import warnings
    warnings.filterwarnings('ignore')  # solver and matmul warnings flood the console
    import utils
    log = io.StringIO()
    t0 = time.time()
    stopped_at, reason = np.nan, ''
    with contextlib.redirect_stdout(log):
        try:
            logs = utils.simulate_model(headless=True, control_scheme=control, experiment='sequence',
                                        model_name=robot, log_qpos=True)
        except utils.SimulationDiverged as error:
            logs, stopped_at, reason = error.logs, error.time, str(error)
    wall = time.time() - t0
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **logs, stopped_at=stopped_at, reason=reason, wall_time=wall)
    tmp.replace(out)
    out.with_suffix('.log').write_text(log.getvalue())
    status = f'stopped at {stopped_at:.2f} s ({reason})' if np.isfinite(stopped_at) else 'complete'
    return robot, control, f'{wall:6.0f} s wall, {status}'


def load_run(cache, robot, control):
    d = np.load(run_path(cache, robot, control))
    return {k: d[k] for k in d.files}


def hold_status(run, robot):
    """Per hold: (steady-state error in m or nan, converged) with the paper's criterion."""
    n_holds = len(SEQUENCE_TARGETS[robot])
    t, x, xd = run['sim_time'], run['x'], run['xd']
    err = np.linalg.norm(x - xd, axis=1)
    out = []
    for k in range(n_holds):
        end = (k + 1) * SEQUENCE_HOLD_SECONDS
        w = (t >= end - SS_WINDOW) & (t < end)
        if np.isfinite(run['stopped_at']) and run['stopped_at'] < end or w.sum() < 3 or not np.all(np.isfinite(err[w])):
            out.append((np.nan, False))
            continue
        ss = err[w].mean()
        rate = np.mean(np.abs(np.gradient(err[w], t[w])))
        out.append((ss, bool(ss <= CONV_ERR and rate < CONV_RATE)))
    return out


def run_all(cache, jobs=2, force=False):
    todo = [(r, c) for r, _ in ROBOTS for c, _ in CONTROLLERS if force or not run_path(cache, r, c).exists()]
    if todo:
        print(f'[sims] {len(todo)} runs to do, {jobs} at a time', flush=True)
        with ProcessPoolExecutor(jobs) as ex:
            futures = [ex.submit(run_one, r, c, run_path(cache, r, c)) for r, c in todo]
            for f in futures:
                robot, control, msg = f.result()
                print(f'[sims] {robot:12s} {control:13s} {msg}', flush=True)
    summarize(cache)


def summarize(cache):
    print('[sims] steady-state error per set point, mm (x = not converged):')
    for robot, rname in ROBOTS:
        for control, cname in CONTROLLERS:
            p = run_path(cache, robot, control)
            if not p.exists():
                continue
            cells = [f'{1e3 * ss:7.2f}' if ok else '      x' for ss, ok in hold_status(load_run(cache, robot, control), robot)]
            print(f'  {rname:7s} {cname:22s}' + ''.join(cells))


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default=str(Path(__file__).with_name('cache')))
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    run_all(a.cache, a.jobs, a.force)
