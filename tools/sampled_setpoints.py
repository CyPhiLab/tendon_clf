#!/usr/bin/env python3
"""Set-point regulation on randomly sampled, reachable targets: 3 robots x 5 controllers.

Targets. Each draw is a constant input u, uniform within INPUT_FRACTION of every actuator's limit. The
full simulation (contacts, joint limits, friction) starts from the robot's usual initial state at rest
and holds u until the robot settles (at most SETTLE_MAX s); where the tracked point comes to rest is the
target, held by (q, u) with q the final configuration. No controller, solver or reference workspace is
involved, and the draws are fixed by the seed. With --inputs radial the size of u is spread evenly
instead: u = u_min + s (v - u_min), v uniform in the input box, s ~ U(0, 1), u_min the allowed input
nearest zero (zero for the Finger and Helix, -0.1 for the SpiRob); uniform draws in many
dimensions make small inputs, and targets near the start, rare. The paper's own set points need holding inputs of at
most about a third of the limit; the rest of the range is left for the transient.

A draw is kept only if
  - it settled: within SETTLE_MAX s, the tracked point stayed within SETTLE_TOL for a whole
    SETTLE_WINDOW (checked one window after another);
  - restarted at rest at (q, u), the tracked point drifts at most VALID_TOL over VALID_TEST s, so the
    target can be recreated from the stored (q, u) alone;
  - no part of the robot touches the floor and no contact penetrates more than MAX_PENETRATION;
  - the target is at least MIN_STEP from the start and MIN_SEPARATION from every target kept so far.
Sampling stops at n targets, or once PATIENCE draws in a row (or MAX_DRAWS per target) add none; a
robot whose rest points saturate then has fewer than n targets, and the shortfall is recorded.

Each target is tagged open-loop stable when, held at (q, u) from rest for STABLE_TEST s with a small
perturbation, the tracked point stays within STABLE_TOL; otherwise feedback is needed to hold it.

Trials. One target per run, from the robot's usual initial state, held HOLD s. A trial converges by
the paper's criterion: mean error at most CONV_ERR and mean |d|e|/dt| below CONV_RATE over the last
SS_WINDOW s. Every controller sees the same targets.

Usage (repo root):
    uv run python tools/sampled_setpoints.py sample --n 30      # results/sampled/targets.json
    uv run python tools/sampled_setpoints.py run --jobs 2       # results/sampled/runs/<robot>_<control>_<k>.npz
    uv run python tools/sampled_setpoints.py summary            # table + results/sampled/summary.json
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

from sequence_benchmark import CONV_ERR, CONV_RATE, SS_WINDOW  # noqa: E402  (the paper's criterion)

ROBOTS = [('tendon', 'Finger'), ('helix', 'Helix'), ('spirob_horz', 'SpiRob')]
CONTROLLERS = [('id_clf_qp', 'Soft ID-CLF-QP (ours)'), ('impedance', 'IC'), ('uosc', 'UIC'),
               ('impedance_QP', 'IC-QP'), ('clf_qp', 'CLF-QP')]
OUT = ROOT / 'results' / 'sampled'
TABLE = ROOT / 'tools' / 'hardware_figs' / 'figures' / 'table_sampled_setpoints.tex'

HOLD = 10.0            # s per trial, as one hold of the paper's sequence
INPUT_FRACTION = 0.35  # constant inputs within this fraction of each actuator's limit
SETTLE_MAX = 30.0      # s: longest a constant input is held from the initial state
SETTLE_WINDOW = 1.0    # s: settled once the tracked point stays within SETTLE_TOL for a whole window
SETTLE_TOL = 0.001     # m
VALID_TEST = 0.5       # s of open-loop hold from rest at (q, u)
VALID_TOL = 0.003      # m: tracked-point drift allowed over VALID_TEST
MAX_PENETRATION = 1.5e-3   # m
MIN_STEP = 0.03        # m: smallest distance from the robot's start to a target
MIN_SEPARATION = 0.02  # m: smallest distance between two targets
STABLE_TEST = 3.0      # s of open-loop hold for the stability tag
STABLE_TOL = 0.005     # m
MAX_DRAWS = 40         # inputs tried per target wanted, before giving up
PATIENCE = 200         # draws in a row without a new target, before giving up on more


def _robot(name):
    from robot import Robot
    with contextlib.chdir(ROOT), contextlib.redirect_stdout(io.StringIO()):
        robot = Robot(name, 'id_clf_qp')
        robot.initialize_simulation_state()
    mujoco.mj_forward(robot.model, robot.data)
    return robot


class Sim:
    """Full simulation of one robot under a constant input."""

    def __init__(self, name):
        self.robot = robot = _robot(name)
        m = self.m = robot.model
        self.d = robot.data
        self.site = m.site(robot.task_site_name).id
        lb, ub = robot.lower_bounds.astype(float), robot.upper_bounds.astype(float)
        limit = np.maximum(np.abs(lb), np.abs(ub))
        self.ulo, self.uhi = np.maximum(lb, -INPUT_FRACTION * limit), np.minimum(ub, INPUT_FRACTION * limit)
        self.plane = {g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE}
        self.q0 = self.d.qpos.copy()
        self.start = self.d.site(self.site).xpos.copy()

    def _rest(self, q, u):
        """Put the simulation at rest at q with input u (deterministic: no solver warm start carried over)."""
        m, d = self.m, self.d
        d.time = 0.0
        d.qpos[:], d.qvel[:] = q, 0.0
        d.act[:] = 0.0
        d.qacc_warmstart[:] = 0.0
        self.robot.apply_control_input(u)
        mujoco.mj_forward(m, d)
        return d.site(self.site).xpos.copy()

    def tracked(self):
        return self.d.site(self.site).xpos.copy()

    def run(self, q, u, seconds, record=0.0):
        """Hold u for `seconds` from rest at q. Returns the final q and the tracked points over the last
        `record` s (at least the final one), or None if the simulation went non-finite."""
        self._rest(q, u)
        n, keep = round(seconds / self.m.opt.timestep), max(1, round(record / self.m.opt.timestep))
        xs = []
        for i in range(n):
            self.robot.apply_control_input(u)
            mujoco.mj_step(self.m, self.d)
            if i >= n - keep:
                xs.append(self.tracked())
        xs = np.array(xs)
        if not (np.all(np.isfinite(self.d.qpos)) and np.all(np.isfinite(xs))):
            return None, None
        return self.d.qpos.copy(), xs

    def settle(self, u):
        """Hold u from rest at the initial state until the tracked point stays within SETTLE_TOL for a whole
        SETTLE_WINDOW (checked window by window), up to SETTLE_MAX s. Returns (q, tracked point, seconds
        held); q is None if the simulation went non-finite (tracked point None) or never settled."""
        self._rest(self.q0, u)
        per = round(SETTLE_WINDOW / self.m.opt.timestep)
        xs = np.empty((per, 3))
        for w in range(round(SETTLE_MAX / SETTLE_WINDOW)):
            for i in range(per):
                self.robot.apply_control_input(u)
                mujoco.mj_step(self.m, self.d)
                xs[i] = self.tracked()
            if not (np.all(np.isfinite(self.d.qpos)) and np.all(np.isfinite(xs))):
                return None, None, (w + 1) * SETTLE_WINDOW
            if np.linalg.norm(xs - xs[-1], axis=1).max() <= SETTLE_TOL:
                return self.d.qpos.copy(), xs[-1].copy(), (w + 1) * SETTLE_WINDOW
        return None, xs[-1].copy(), SETTLE_MAX

    def drift(self, q, u, seconds):
        """Tracked-point drift over `seconds` of open-loop hold from rest at (q, u)."""
        x0 = self._rest(q, u)
        _, xs = self.run(q, u, seconds)
        return np.inf if xs is None else float(np.linalg.norm(xs[-1] - x0))

    def contacts(self, q, u):
        """At rest at (q, u): (floor contacts, deepest penetration in m)."""
        d = self.d
        self._rest(q, u)
        floor = sum(d.contact[c].geom1 in self.plane or d.contact[c].geom2 in self.plane for c in range(d.ncon))
        depth = max((-d.contact[c].dist for c in range(d.ncon)), default=0.0)
        return int(floor), float(depth)

    def stable(self, q, u, rng):
        """Open-loop stable: held at (q, u) from rest with a small perturbation, the tracked point stays put."""
        x0 = self._rest(q, u)
        _, xs = self.run(q + rng.normal(0.0, 1e-3, q.size), u, STABLE_TEST)
        return xs is not None and bool(np.linalg.norm(xs[-1] - x0) < STABLE_TOL)


def sample_targets(name, n, seed, inputs='uniform'):
    """n targets for one robot: rest points of the tracked point under random constant inputs."""
    sim = Sim(name)
    rng = np.random.default_rng(seed)
    keys = ('targets', 'q', 'u', 'drift', 'stable', 'settle_s')
    out = {k: [] for k in keys}
    rejected = {'diverged': 0, 'not settled': 0, 'moves at rest': 0, 'floor contact': 0, 'penetration': 0,
                'too close to start': 0, 'not a new point': 0}
    t0, draws, last_kept = time.time(), 0, 0
    while len(out['targets']) < n and draws < MAX_DRAWS * n and draws - last_kept < PATIENCE:
        draws += 1
        u = rng.uniform(sim.ulo, sim.uhi)
        if inputs == 'radial':   # size spread evenly: scaled toward the smallest allowed input by s ~ U(0, 1)
            u_min = np.clip(0.0, sim.ulo, sim.uhi)
            u = u_min + rng.uniform() * (u - u_min)
        q, target, held = sim.settle(u)
        reason = None
        if q is None:
            reason = 'diverged' if target is None else 'not settled'
        else:
            floor, depth = sim.contacts(q, u)
            if floor:
                reason = 'floor contact'
            elif depth > MAX_PENETRATION:
                reason = 'penetration'
            elif np.linalg.norm(target - sim.start) < MIN_STEP:
                reason = 'too close to start'
            elif any(np.linalg.norm(target - np.array(t)) < MIN_SEPARATION for t in out['targets']):
                reason = 'not a new point'
            else:
                drift = sim.drift(q, u, VALID_TEST)
                if drift > VALID_TOL:
                    reason = 'moves at rest'
        if reason:
            rejected[reason] += 1
            continue
        values = (target, q, u, drift, sim.stable(q, u, rng), held)
        for k, v in zip(keys, values):
            out[k].append(v.tolist() if isinstance(v, np.ndarray) else v)
        last_kept = draws
        print(f'  {name}: {len(out["targets"])}/{n} after {draws} draws ({time.time() - t0:.0f} s)', flush=True)
    if len(out['targets']) < n:   # a shortfall is a result (the rest points saturate), not an error
        why = f'{PATIENCE} draws in a row without a new target' if draws - last_kept >= PATIENCE else f'{draws} draws'
        print(f'  {name}: WARNING only {len(out["targets"])} of {n} targets, stopped after {why}', flush=True)
    return dict(start=sim.start.tolist(), rejected=rejected, draws=draws, wanted=n,
                input_lo=sim.ulo.tolist(), input_hi=sim.uhi.tolist(), **out)


def run_path(robot, control, k, out=None):
    return (out or OUT) / 'runs' / f'{robot}_{control}_{k:03d}.npz'


def run_one(robot, control, k, target, out_dir=None):
    """One trial (in a worker process); saves its trace and returns (robot, control, k, seconds)."""
    os.chdir(ROOT)
    with contextlib.suppress(OSError):
        os.nice(10)
    import warnings
    warnings.filterwarnings('ignore')
    import utils
    stopped_at, reason = np.nan, ''
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            logs = utils.simulate_model(headless=True, control_scheme=control, experiment='set',
                                        target_pos=np.asarray(target), model_name=robot, sim_duration=HOLD)
        except utils.SimulationDiverged as error:
            logs, stopped_at, reason = error.logs, error.time, str(error)
    out = run_path(robot, control, k, out_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, t=logs['sim_time'], x=logs['x'], xd=logs['xd'], ctrl_time=logs['ctrl_time'],
                        target=np.asarray(target), stopped_at=stopped_at, reason=reason)
    tmp.replace(out)
    return robot, control, k, time.time() - t0


def trial_status(run):
    """(steady-state error in m or nan, converged) for one trial."""
    t, err = run['t'], np.linalg.norm(run['x'] - run['xd'], axis=1)
    w = (t >= HOLD - SS_WINDOW - 1e-9) & (t <= HOLD + 1e-9)
    if np.isfinite(run['stopped_at']) or w.sum() < 3 or not np.all(np.isfinite(err[w])):
        return np.nan, False
    ss = err[w].mean()
    rate = np.mean(np.abs(np.gradient(err[w], t[w])))
    return float(ss), bool(ss <= CONV_ERR and rate < CONV_RATE)


def load_targets():
    return json.loads((OUT / 'targets.json').read_text())


def cmd_sample(args):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'targets.json'
    keep = json.loads(path.read_text())['robots'] if path.exists() and args.robots else {}
    data = {'n': args.n, 'seed': args.seed, 'robots': keep, 'method': 'rest point under a random constant input', 'inputs': args.inputs,
            'input_fraction': INPUT_FRACTION, 'settle_max_s': SETTLE_MAX, 'settle_window_s': SETTLE_WINDOW,
            'settle_tol_m': SETTLE_TOL, 'valid_test_s': VALID_TEST, 'valid_tol_m': VALID_TOL,
            'max_penetration_m': MAX_PENETRATION, 'min_step_m': MIN_STEP, 'min_separation_m': MIN_SEPARATION,
            'stable_test_s': STABLE_TEST, 'stable_tol_m': STABLE_TOL, 'patience': PATIENCE}
    for i, (robot, label) in enumerate(ROBOTS):
        if args.robots and robot not in args.robots:
            continue
        data['robots'][robot] = s = sample_targets(robot, args.n, args.seed + i, args.inputs)
        path.write_text(json.dumps(data, indent=1))
        steps = np.linalg.norm(np.array(s['targets']) - np.array(s['start']), axis=1)
        print(f'{label:7s} {len(s["targets"])}/{args.n} targets, {sum(s["stable"])} open-loop stable; step from start '
              f'{1e3 * steps.min():.0f} to {1e3 * steps.max():.0f} mm (median {1e3 * np.median(steps):.0f}); '
              f'{s["draws"]} draws; rejected: {s["rejected"]}', flush=True)


def cmd_run(args):
    """Run the missing trials, interleaved (target, then robot, then controller) so the running tallies
    cover every robot and controller from the start, and print each trial as it finishes."""
    from concurrent.futures import as_completed
    targets = load_targets()['robots']
    robots = [r for r, _ in ROBOTS if r in targets]
    most = max(len(targets[r]['targets'][:args.limit]) for r in robots) if robots else 0
    todo = [(r, c, k, targets[r]['targets'][k]) for k in range(most) for r in robots for c, _ in CONTROLLERS
            if k < len(targets[r]['targets'][:args.limit]) and (args.force or not run_path(r, c, k).exists())]
    print(f'{len(todo)} trials to run, {args.jobs} at a time', flush=True)
    t0 = time.time()
    tally = {}   # (robot, control) -> [converged, done]
    with ProcessPoolExecutor(args.jobs) as ex:
        futures = [ex.submit(run_one, r, c, k, tgt, OUT) for r, c, k, tgt in todo]
        for i, fut in enumerate(as_completed(futures)):
            robot, control, k, wall = fut.result()
            run = dict(np.load(run_path(robot, control, k)))
            ss, ok = trial_status(run)
            step = np.linalg.norm(np.array(targets[robot]['targets'][k]) - np.array(targets[robot]['start']))
            t = tally.setdefault((robot, control), [0, 0])
            t[0] += ok
            t[1] += 1
            print(f'  [{i + 1:3d}/{len(todo)} {time.time() - t0:5.0f} s] {robot:11s} {control:12s} #{k:<2d} '
                  f'step {1e3 * step:3.0f} mm  SS err {1e3 * ss:6.1f} mm  {"CONVERGED" if ok else "failed   "}  '
                  f'tally {t[0]}/{t[1]}', flush=True)
            if (i + 1) % 25 == 0 or i + 1 == len(todo):
                print('  running tallies: ' + ' | '.join(
                    f'{r}: ' + ' '.join(f'{c}={tally[(r, c)][0]}/{tally[(r, c)][1]}' for c, _ in CONTROLLERS
                                         if (r, c) in tally) for r in robots), flush=True)
    cmd_summary(args)


def cmd_summary(args):
    targets = load_targets()['robots']
    summary = {}
    print(f'Converged set points (SS error <= {1e3 * CONV_ERR:g} mm, rate < {1e3 * CONV_RATE:g} mm/s), '
          f'and SS error over converged trials, median [IQR] mm:')
    for robot, rlabel in ROBOTS:
        if robot not in targets:
            continue
        n = len(targets[robot]['targets'][:args.limit])
        summary[robot] = {}
        for control, clabel in CONTROLLERS:
            paths = [run_path(robot, control, k) for k in range(n)]
            if not all(p.exists() for p in paths):
                continue
            status = [trial_status(dict(np.load(p))) for p in paths]
            stopped = sum(np.isfinite(float(np.load(p)['stopped_at'])) for p in paths)
            ss = np.array([s for s, ok in status if ok])
            summary[robot][control] = dict(n=n, converged=int(sum(ok for _, ok in status)), stopped=int(stopped),
                                           ss_mm=(1e3 * np.array([s for s, _ in status])).tolist(),
                                           converged_mask=[ok for _, ok in status])
            q = np.percentile(1e3 * ss, [25, 50, 75]) if len(ss) else [np.nan] * 3
            print(f'  {rlabel:7s} {clabel:22s} {summary[robot][control]["converged"]:3d}/{n}'
                  f'   {q[1]:7.2f} [{q[0]:.2f}, {q[2]:.2f}]   stopped early: {stopped}')
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1))
    if args.table:
        write_table(summary, args.table)


def write_table(summary, out):
    robots = [(r, lab) for r, lab in ROBOTS if summary.get(r)]
    n = {r: next(iter(summary[r].values()))['n'] for r, _ in robots}
    lines = [r'\begin{table}[t]', r'\centering',
             r'\caption{Set-point regulation on randomly sampled reachable targets: set points converged (out of '
             + ', '.join(f'{n[r]} for the {lab}' for r, lab in robots)
             + r') and median steady-state error over the converged trials. Each target is the rest position '
             r'of the tracked point under a constant input within the input bounds; every controller sees the '
             r'same targets. Converged: SS error at most 20\,mm and SS error rate below 1\,mm/s over the last '
             r'2\,s of a 10\,s hold.}',
             r'\label{tab:sampled_setpoints}', r'\setlength{\tabcolsep}{4pt}', r'\resizebox{\linewidth}{!}{%',
             r'\begin{tabular}{l' + 'cc' * len(robots) + '}', r'\toprule',
             ' & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{\textbf{{{lab}}}}}' for _, lab in robots) + r' \\',
             ''.join(rf'\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(robots))),
             r'\textbf{Controller} & ' + ' & '.join(['Conv.', 'SS (mm)'] * len(robots)) + r' \\', r'\midrule']
    for control, clabel in CONTROLLERS:
        cells = []
        for robot, _ in robots:
            s = summary[robot].get(control)
            if s is None:
                cells += ['--', '--']
                continue
            ss = [e for e, ok in zip(s['ss_mm'], s['converged_mask']) if ok]
            best = s['converged'] == max(v['converged'] for v in summary[robot].values())
            conv = f"{s['converged']}/{s['n']}"
            cells += [rf'\textbf{{{conv}}}' if best else conv, f'{np.median(ss):.2f}' if ss else '--']
        lines.append(f'{clabel} & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    Path(out).write_text('\n'.join(lines) + '\n')
    print(f'wrote {out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['sample', 'run', 'summary'])
    ap.add_argument('--n', type=int, default=30, help='targets per robot (sample)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--robots', nargs='*', help='sample only these robots, keeping the others in targets.json')
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--limit', type=int, default=None, help='use only the first N targets of each robot')
    ap.add_argument('--force', action='store_true', help='rerun trials that already have results')
    ap.add_argument('--inputs', choices=['uniform', 'radial'], default='uniform',
                    help='sample: inputs uniform in the input box, or with their size spread evenly (radial)')
    ap.add_argument('--out', type=Path, default=None,
                    help='results directory (default results/sampled, or results/sampled_radial with --inputs radial)')
    ap.add_argument('--table', type=Path, default=None, help=f'write the LaTeX table here (e.g. {TABLE.relative_to(ROOT)})')
    args = ap.parse_args()
    global OUT
    OUT = args.out or (OUT.with_name('sampled_radial') if args.inputs == 'radial' else OUT)
    {'sample': cmd_sample, 'run': cmd_run, 'summary': cmd_summary}[args.stage](args)


if __name__ == '__main__':
    main()
