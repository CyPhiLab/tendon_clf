"""Track a planned trajectory (plan.npz from plan_path.py or plan_mjpc.py) with each controller and score it.

Controller variants (names on the command line):
  ID-CLF-QP            ours, repo defaults (SpiRob beta = 50)
  ID-CLF-QP beta200    ours with the previous SpiRob default, beta = 200
  IC, UIC, IC-QP, CLF-QP                    baselines, repo default gains
  <baseline> Kp<s> Kd<k>                    baseline with Kp scaled by s (Kd = 2 sqrt(Kp)), then Kd scaled by k,
                                            e.g. "IC-QP Kp1 Kd4"; the benchmark sweeps s in {0.25,0.5,1,2}, k in {1,2,4}
  <baseline> tuned                          the gains chosen on the tuning set (TUNED below)
Modes: track (plan position, velocity and acceleration; the benchmark's mode) and set (position only, zero target
velocity, like an interactive drag).

Scores (planning/metrics.py) are against the plan and against the plan's desired path. Writes results.json and (unless --no-trace) one
trace .npz per run (t, x, and with --log-qpos the joint angles every 20 ms) into --out (default $RUN_DIR).

Usage (repo root): uv run python -u planning/track_plan.py PLAN.npz [VARIANT ...] [--modes track] [--workers 4] [--log-qpos]
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from planning.metrics import score  # noqa: E402

BASELINES = {'IC': 'impedance', 'UIC': 'uosc', 'IC-QP': 'impedance_QP', 'CLF-QP': 'clf_qp'}
# Gains chosen by average distance from the plan over the 14 tuning plans (12-point sweep), see planning/README.md.
TUNED = {'IC': 'Kp0.25 Kd2', 'UIC': 'Kp0.5 Kd4', 'IC-QP': 'Kp1 Kd4', 'CLF-QP': 'Kp0.25 Kd1'}
DEFAULT_VARIANTS = ['ID-CLF-QP', 'ID-CLF-QP beta200'] + list(BASELINES) + [f'{b} tuned' for b in BASELINES]


def parse_variant(v):
    """-> (control_scheme, beta or None, Kp scale, Kd scale)."""
    if v == 'ID-CLF-QP':
        return 'id_clf_qp', None, 1.0, 1.0
    if v.startswith('ID-CLF-QP beta'):
        return 'id_clf_qp', float(v.split('beta')[1]), 1.0, 1.0
    name, *rest = v.split(' ')
    if name not in BASELINES:
        raise ValueError(f'unknown controller variant {v!r}')
    if rest == ['tuned']:
        rest = TUNED[name].split(' ')
    kp = float(rest[0][2:]) if rest else 1.0
    kd = float(rest[1][2:]) if len(rest) > 1 else 1.0
    return BASELINES[name], None, kp, kd


def trial(args):
    variant, mode, plan_path, out, log_qpos, save_trace = args
    with contextlib.suppress(OSError):
        os.nice(10)
    import warnings
    warnings.filterwarnings('ignore')
    os.chdir(ROOT)
    import robot as robot_mod
    import utils
    scheme, beta, kp_s, kd_s = parse_variant(variant)

    # Hooks (process-local): remember the live Robot (for the simulation time) and scale baseline gains.
    if not hasattr(robot_mod.Robot, '_bench_orig_init'):
        robot_mod.Robot._bench_orig_init = robot_mod.Robot.__init__
        robot_mod.Robot._bench_orig_setup = robot_mod.Robot._setup_clf_matrices

        def init(self, *a, **k):
            robot_mod.Robot._bench_orig_init(self, *a, **k)
            robot_mod._BENCH_LATEST = self
        robot_mod.Robot.__init__ = init

    def setup(self):
        if self.control_scheme != 'id_clf_qp':
            self.Kp = self.Kp * kp_s
            self.Kd = 2 * np.sqrt(self.Kp) * kd_s
        robot_mod.Robot._bench_orig_setup(self)
    robot_mod.Robot._setup_clf_matrices = setup if (kp_s, kd_s) != (1.0, 1.0) else robot_mod.Robot._bench_orig_setup

    P = np.load(plan_path)
    pt, Tend = P['t'], float(P['t'][-1])
    interp = lambda key, s: np.array([np.interp(s, pt, P[key][:, j]) for j in range(3)])  # noqa: E731
    first = {}

    def now():
        tt = robot_mod._BENCH_LATEST.data.time
        return tt - first.setdefault('t0', tt)

    if mode == 'set':
        utils.set_target = lambda tp, mn: interp('x_plan', now())
        exp = 'set'
    else:   # simulate_model's 'tracking' experiment, with the plan as the trajectory
        utils.resolve_omega = lambda *a, **k: 4 * np.pi / Tend       # makes simulate_model run for Tend
        utils.circular_trajectory = lambda t, *a, **k: {'pos': interp('x_plan', now()), 'vel': interp('v_plan', now()),
                                                       'acc': interp('a_plan', now())}
        exp = 'tracking'
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            logs = utils.simulate_model(headless=True, control_scheme=scheme, experiment=exp, target_pos=P['x_plan'][0],
                                        model_name='spirob_horz', sim_duration=Tend, beta=beta, log_qpos=log_qpos)
            stop = ''
        except utils.SimulationDiverged as err:
            logs, stop = err.logs, f'diverged at {err.time:.1f} s'
    t = np.asarray(logs['sim_time'])
    x = np.asarray(logs['x'])
    t0 = t[0]
    t = t - t0
    trace = dict(t=t, x=x)
    if log_qpos and len(logs.get('qpos', [])):
        trace.update(qpos=np.asarray(logs['qpos'])[::20], qpos_t=np.asarray(logs['qpos_time'])[::20] - t0)
    if save_trace:
        np.savez(Path(out) / f"trace_{mode}_{variant.replace(' ', '_')}.npz", **trace)
    res = score(t, x, pt, P['x_plan'], pt, P['xd'])
    res['stop'] = stop
    return res


def fmt(name, r):
    return (f"{name:28s} vs plan mean {1e3 * r['plan_mean']:6.1f}  p95 {1e3 * r['plan_p95']:6.1f}  max {1e3 * r['plan_max']:6.1f}"
            f" | vs desired mean {1e3 * r.get('desired_mean', np.nan):6.1f} | accel {r['acc_rms']:5.2f}"
            f" | holds<2mm {r.get('holds_within_2mm', 0)}/{len(r.get('hold_final', []))} {r.get('stop', '')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('plan')
    ap.add_argument('variants', nargs='*', default=DEFAULT_VARIANTS)
    ap.add_argument('--modes', nargs='*', default=['track'], choices=['track', 'set'])
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--log-qpos', action='store_true')
    ap.add_argument('--no-trace', action='store_true', help='write only results.json (no per-run trace .npz)')
    ap.add_argument('--out', default=os.environ.get('RUN_DIR', '.'))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for v in a.variants:
        parse_variant(v)   # fail early on a typo
    P = np.load(a.plan)
    plan_self = score(P['t'], P['x_plan'], P['t'], P['x_plan'], P['t'], P['xd'])
    print(f'{a.plan}: {P["t"][-1]:.1f} s\n' + fmt('(plan itself)', plan_self), flush=True)
    t0, res = time.time(), {}
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(trial, (v, m, a.plan, out, a.log_qpos, not a.no_trace)): (v, m) for m in a.modes for v in a.variants}
        for f in as_completed(futs):
            v, m = futs[f]
            res[f'{m}:{v}'] = f.result()
            print(f'[{time.time() - t0:4.0f}s] ' + fmt(f'{m}:{v}', res[f'{m}:{v}']), flush=True)
    print('\nsummary (mm; accel = tip acceleration RMS, m/s^2)')
    print(fmt('(plan itself)', plan_self))
    for m in a.modes:
        for v in a.variants:
            print(fmt(f'{m}:{v}', res[f'{m}:{v}']))
    json.dump(dict(plan=str(Path(a.plan).resolve()), plan_self=plan_self, results=res), open(out / 'results.json', 'w'), indent=1)
    print(f'wrote {out / "results.json"}')


if __name__ == '__main__':
    main()
