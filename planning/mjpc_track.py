"""MJPC as a tracking baseline: MJPC (SpiRob Track task) follows each committed plan's tip path as its reference, its
commands are replayed on tendon_clf's own plant (make() + mjtrajopt Sim, zero warm start as MJPC uses), and the replayed
tip path is scored like the controllers (planning/metrics.py). The result is merged into the benchmark's
results/planning/tracking/<set>/<planner>/<path>/results.json as "track:MJPC tracker".

Config: the efficient tuned setting from the MJPC sweep: predictive sampling, 0.5 s horizon, exploration 0.1,
32 samples, effort weight 0.001, joint-velocity weight 0.0001, 1 planning iteration per 20 ms tick (about 0.15x real
time, about 2.5 min per 24 s plan on 8 threads). The sweep's slower configs (64 samples, 2-4 iterations: 0.02-0.04x
real time) were 1-2 mm more accurate. MJPC has a perfect model and preview, but runs far slower than real time
and is stochastic.

Needs the spirob_track_plan binary (planning/README.md). Usage (repo root):
  uv run python -u planning/mjpc_track.py [--results results/planning/tracking] [--sets ...] [--planners ...] [--paths ...]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from planning.metrics import score  # noqa: E402

NAME = 'MJPC tracker'
CONFIG = ['--iters', '1', '--set', 'w.effort=0.001', '--set', 'w.qvel=0.0001', '--set', 'agent_horizon=0.5',
          '--set', 'sampling_exploration=0.1', '--set', 'sampling_trajectories=32']


def replay(mjpc_plan):
    """Tip path of MJPC's commands on tendon_clf's plant from its rest state (zero solver warm start, as MJPC)."""
    from mjtrajopt import Sim
    from planning.plan_path import tips_from_states
    from planning.spirob_mjtrajopt import make
    p = np.load(mjpc_plan)
    system, controls, x0 = make(control_dt=float(p['control_dt']))
    with Sim(system, controls, nthread=1) as sim:
        _, w = sim.initial(x0, p['u'][0])
        tr = sim.run(x0, p['u'], np.zeros_like(w))
    xs = tips_from_states(system, tr.x)
    return np.arange(len(xs)) * float(p['control_dt']), xs, float(np.abs(xs - p['x_plan']).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=str(ROOT / 'results' / 'planning' / 'tracking'))
    ap.add_argument('--work', default=os.environ.get('RUN_DIR', '/tmp/mjpc_track'))
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--sets', nargs='*', default=['tuning', 'heldout'])
    ap.add_argument('--planners', nargs='*', default=['mjtrajopt', 'mjpc'])
    ap.add_argument('--paths', nargs='*', default=None)
    a = ap.parse_args()
    plans = sorted((ROOT / 'results' / 'planning' / 'plans').glob('*/*/*.npz'))
    plans = [p for p in plans if p.parts[-3] in a.sets and p.parts[-2] in a.planners and (a.paths is None or p.stem in a.paths)]
    print(f'{len(plans)} plans, MJPC config: {" ".join(CONFIG)}', flush=True)
    for n, plan in enumerate(plans, 1):
        s, pl, p = plan.parts[-3], plan.parts[-2], plan.stem
        work = Path(a.work) / s / pl / p
        work.mkdir(parents=True, exist_ok=True)
        P = np.load(plan)
        ref = work / 'reference.npz'                       # the plan's tip path as MJPC's reference
        np.savez(ref, t=P['t'], xd=P['x_plan'])
        t0 = time.time()
        with open(work / 'log.txt', 'w') as log:
            subprocess.run([sys.executable, '-u', str(ROOT / 'planning' / 'plan_mjpc.py'), str(ref), '--threads', str(a.threads), *CONFIG],
                           check=True, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=dict(os.environ, RUN_DIR=str(work)))
        wall = time.time() - t0
        t, x, drift = replay(work / 'plan.npz')
        res = score(t, x, P['t'], P['x_plan'], P['t'], P['xd'])
        res.update(stop='', wall_s=wall, realtime_factor=float(P['t'][-1]) / wall, replay_vs_mjpc_max=drift, config=' '.join(CONFIG))
        f = Path(a.results) / s / pl / p / 'results.json'
        d = json.load(open(f)) if f.exists() else dict(plan=str(plan), results={})
        d['results'][f'track:{NAME}'] = res
        f.parent.mkdir(parents=True, exist_ok=True)
        json.dump(d, open(f, 'w'), indent=1)
        print(f'[{n}/{len(plans)}] {s}/{pl}/{p}: vs plan mean {1e3 * res["plan_mean"]:.1f} mm (max {1e3 * res["plan_max"]:.1f}), '
              f'vs desired {1e3 * res["desired_mean"]:.1f} mm, {res["realtime_factor"]:.3f}x real time, replay drift '
              f'{1e3 * drift:.2f} mm', flush=True)


if __name__ == '__main__':
    main()
