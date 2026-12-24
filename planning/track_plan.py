"""Track a planned trajectory (plan.npz from plan_path.py or plan_mjpc.py) with each controller and score it.

Controller variants (names on the command line):
  ID-CLF-QP            ours, repo defaults (beta from robot.py: SpiRob 50, tendon 10, helix 100)
  ID-CLF-QP beta<b>    ours with beta = b (e.g. beta200, SpiRob's previous default; the benchmark sweeps a beta grid)
  ID-CLF-QP [beta<b>] Kp<s> Kd<k>           ours with its task-space gains scaled like the baselines' (Kd = 2 sqrt(Kp) x k)
  ID-CLF-QP ... task<x> regu<y> regqdd<z> clfe<w>   ours with QP weights scaled: reg_task_acc x x, reg_u x y, reg_qdd x z,
                                            CLF convergence parameter e x w
  ID-CLF-QP ... fullid                      ours with full inverse dynamics (all rows hard) instead of relaxed ID
  ID-CLF-QP ... dob<ms> [dobm]              ours with the disturbance observer, filter time constant <ms> milliseconds;
                                            dobm: matched part only (projection onto the range of B)
                                            dobraw: old residual, counting constraint forces as disturbance
  ID-CLF-QP ... unact<w>                    ours with the soft unactuated-dynamics penalty reg_unact = w
  ID-CLF-QP ... actslack<w>                 ours with soft actuated rows: slack s on B^+(M qdd + h) - u, cost w |s|^2
  ID-CLF-QP ... cons | conseq               ours with the active joint-limit/contact rows as force variables (lam >= 0,
                                            friction box); cons: no acceleration into them, conseq: contacts kept
  ID-CLF-QP ... conssoft                    ours with MuJoCo's soft-constraint law on the active rows folded into M, h
  ID-CLF-QP ... stops                       ours with each loaded joint stop locked: stop force lam >= 0 in the
                                            dynamics, no acceleration of that joint (joint limits only, no contacts)
  IC, UIC, IC-QP, CLF-QP                    baselines, repo default gains
  <baseline> Kp<s> Kd<k>                    baseline with Kp scaled by s (Kd = 2 sqrt(Kp)), then Kd scaled by k,
                                            e.g. "IC-QP Kp1 Kd4"; the benchmark sweeps s in {0.25,0.5,1,2,4}, k in {1,2,4}
  <baseline> tuned                          the gains chosen on the robot's tuning set (TUNED below)
Modes: track (plan position, velocity and acceleration; the benchmark's mode) and set (position only, zero target
velocity, like an interactive drag).

Scores (planning/metrics.py) are against the plan and against the plan's desired path. Writes results.json and (unless --no-trace) one
trace .npz per run (t, x, and with --log-qpos the joint angles every 20 ms) into --out (default $RUN_DIR).

The robot is read from the plan file (default spirob_horz) or given with --robot.

helix9 and myohand (robot_mjtrajopt.DEMO_ROBOTS) run in their demo loops, like the paper's set-point results for them
(tools/sequence_demo_robots.py; mj_forward before every controller call, start from the demo's settled pose = the plan's
first state). There, the baselines' plain names (IC, ...) mean the gains tuned on the set-point reach cases
(sequence_demo_robots.TUNED, used in the paper's set-point table), and "<baseline> Kp<s> Kd<k>" scales those: Kp x s,
Kd = (tuned damping factor) 2 sqrt(Kp) x k. The other QP weights stay at their set-point-tuned values.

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
# Per robot: baseline gains chosen by average distance from the plan over its tuning plans (12-point sweep, see
# planning/README.md and summarize.py). Robots missing here have no 'tuned' variant until their sweep is run.
TUNED = {'spirob_horz': {'IC': 'Kp0.25 Kd2', 'UIC': 'Kp0.5 Kd4', 'IC-QP': 'Kp1 Kd4', 'CLF-QP': 'Kp0.25 Kd1'}}
BETA_GRID = (0, 10, 25, 50, 100, 200)
QP_WEIGHTS = {'task': 'reg_task_acc', 'regu': 'reg_u', 'regqdd': 'reg_qdd', 'clfe': 'e'}   # variant token -> robot attribute (scaled); clfe = CLF rate parameter e


def qp_weight_scales(v):
    """{robot attribute: scale} from an ID-CLF-QP variant's task<x>/regu<y>/regqdd<z> tokens."""
    out = {}
    for tok in v.split(' ')[1:] if v.startswith('ID-CLF-QP') else []:
        for k in sorted(QP_WEIGHTS, key=len, reverse=True):
            if tok.startswith(k):
                out[QP_WEIGHTS[k]] = float(tok[len(k):])
                break
    return out


def default_variants(robot='spirob_horz'):
    v = ['ID-CLF-QP'] + (['ID-CLF-QP beta200'] if robot == 'spirob_horz' else []) + list(BASELINES)
    return v + ([f'{b} tuned' for b in BASELINES] if robot in TUNED else [])


DEFAULT_VARIANTS = default_variants()


def parse_variant(v, robot='spirob_horz'):
    """-> (control_scheme, beta or None, Kp scale, Kd scale)."""
    if v.startswith('ID-CLF-QP'):
        beta, kp, kd = None, 1.0, 1.0
        for tok in v.split(' ')[1:]:
            if tok.startswith('beta'):
                beta = float(tok[4:])
            elif tok.startswith('Kp'):
                kp = float(tok[2:])
            elif tok.startswith('Kd'):
                kd = float(tok[2:])
            elif tok not in ('fullid', 'dobm', 'dobraw', 'cons', 'conseq', 'conssoft', 'stops') and not tok.startswith(('dob', 'unact', 'actslack')) and not any(tok.startswith(k) for k in QP_WEIGHTS):
                raise ValueError(f'unknown controller variant {v!r}')
        return 'id_clf_qp', beta, kp, kd
    name, *rest = v.split(' ')
    if name not in BASELINES:
        raise ValueError(f'unknown controller variant {v!r}')
    if rest == ['tuned']:
        if robot not in TUNED:
            raise ValueError(f'no tuned gains for {robot} yet (run benchmark.py --sweep and summarize.py)')
        rest = TUNED[robot][name].split(' ')
    kp = float(rest[0][2:]) if rest else 1.0
    kd = float(rest[1][2:]) if len(rest) > 1 else 1.0
    return BASELINES[name], None, kp, kd


def _variant_tokens(r, variant):
    for tok in variant.split(' ')[1:]:
        if tok == 'fullid':
            r.full_id = True
        elif tok.startswith('unact'):
            r.reg_unact = float(tok[5:])
        elif tok.startswith('actslack'):
            r.act_slack = float(tok[8:])


def demo_trial(variant, mode, plan_path, out, save_trace, robot, attrs, abort, on_step=None):
    """One tracking run in the robot's demo loop (helix9/demo.py, myohand/demo.py). Same scoring as trial().
    on_step(hx, k, xd): called after every control step (before mj_step), e.g. to record states for a render."""
    import mujoco
    sys.path.insert(0, str(ROOT / 'tools'))
    import sequence_demo_robots as sdr
    scheme, beta, kp_s, kd_s = parse_variant(variant, robot)
    with contextlib.redirect_stdout(io.StringIO()):
        hx, _, _ = sdr.make(robot)            # settled at the demo's start = the plan's first state
    name = sdr.demo_name(robot, scheme)      # CLF-QP over u on helix9 and myohand5
    r, ctrl = hx.robots[name], hx.controllers[name]
    if scheme == 'id_clf_qp':
        kd0 = r.Kd / (2 * np.sqrt(r.Kp))
        if beta is not None:
            r.beta = beta
        for attr, f in qp_weight_scales(variant).items():
            setattr(r, attr, getattr(r, attr) * f)
        _variant_tokens(r, variant)
    else:
        tuned = dict(sdr.TUNED.get(robot, {}).get(scheme, {}))
        sdr.apply_tuned(r, tuned)
        kd0 = tuned.get('kd', 1.0)
    if (kp_s, kd_s) != (1.0, 1.0):
        r.Kp = r.Kp * kp_s
        r.Kd = kd0 * 2 * np.sqrt(r.Kp) * kd_s
    for k_, v_ in attrs.items():
        setattr(r, k_, v_)
    r._setup_clf_matrices()

    P = np.load(plan_path)
    pt, Tend = P['t'], float(P['t'][-1])
    ncol = P['x_plan'].shape[1]              # 3, or 15 on myohand5 (five stacked tips)
    interp = lambda key, s: np.array([np.interp(s, pt, P[key][:, j]) for j in range(ncol)])  # noqa: E731
    from planning.metrics import tip_dist
    m, d = hx.m, hx.d
    q_plan0 = P['qpos'][0]
    if q_plan0.shape == d.qpos.shape and np.abs(q_plan0 - d.qpos).max() > 1e-9:
        raise RuntimeError(f'plan start differs from the demo start by {np.abs(q_plan0 - d.qpos).max():.2e}')
    dt = hx.dt
    n = int(round(Tend / dt))
    every = max(1, int(round(0.002 / dt)))     # trace at 500 Hz
    T, X = [], []
    prev, stop, far_since, nfail = None, '', None, 0
    zero = np.zeros(ncol)
    mshape = d.mocap_pos[hx.mocap].shape
    for k in range(n + 1):
        s_ = k * dt
        xd = interp('x_plan', s_)
        vd, ad = (interp('v_plan', s_), interp('a_plan', s_)) if mode == 'track' else (zero, zero)
        d.mocap_pos[hx.mocap] = xd.reshape(mshape)
        mujoco.mj_forward(m, d)
        x = d.site_xpos[hx.site].ravel().copy()
        if k % every == 0:
            T.append(s_)
            X.append(x)
        if not np.all(np.isfinite(x)) or tip_dist(x, xd) > 2.0:
            stop = f'diverged at {s_:.1f} s'
            break
        if abort is not None:
            if tip_dist(x, xd) > abort[0]:
                far_since = s_ if far_since is None else far_since
                if s_ - far_since > abort[1]:
                    stop = f'aborted at {s_:.1f} s: more than {1e3 * abort[0]:.0f} mm off for {abort[1]:g} s'
                    break
            else:
                far_since = None
        if k == n:
            break
        try:
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                res = ctrl(r, vd, ad, xd - x, prev)
        except Exception as exc:   # noqa: BLE001  (a solver blow-up ends the run like a divergence)
            stop = f'{type(exc).__name__} at {s_:.1f} s'
            break
        out_txt = buf.getvalue()
        nfail += int('failed' in out_txt or 'DAQP' in out_txt)
        prev = res.previous_solution
        if on_step is not None:
            on_step(hx, k, xd)
        mujoco.mj_step(m, d)
    t, x = np.array(T), np.array(X)
    if save_trace:
        np.savez(Path(out) / f"trace_{mode}_{variant.replace(' ', '_')}.npz", t=t, x=x)
    res = score(t, x, pt, P['x_plan'], pt, P['xd'])
    res['stop'] = stop
    res['qp_failures'] = nfail
    res['gains'] = dict(Kp=float(r.Kp), Kd=float(r.Kd))
    if stop:
        floor = abort[0] if abort is not None else 0.25
        for k_ in ('plan_mean', 'plan_p95', 'plan_max', 'desired_mean'):
            if k_ in res:
                res[k_] = max(res[k_], floor)
        res['failed'] = True
    return res


def trial(args):
    variant, mode, plan_path, out, log_qpos, save_trace = args[:6]
    robot = args[6] if len(args) > 6 else None
    if robot is None:   # planning/ablate.py passes 6 fields: read the robot from the plan
        P_ = np.load(plan_path)
        robot = str(P_['robot']) if 'robot' in P_ else 'spirob_horz'
    attrs = args[7] if len(args) > 7 else {}   # robot attribute overrides (--set-attr), e.g. a model-config fix
    abort = args[8] if len(args) > 8 else None  # (distance m, time s): stop a run that stays this far off this long
    robust = args[9] if len(args) > 9 else None  # robustness condition (planning/robustness.py)
    with contextlib.suppress(OSError):
        os.nice(10)
    import warnings
    warnings.filterwarnings('ignore')
    os.chdir(ROOT)
    from planning.robot_mjtrajopt import DEMO_ROBOTS
    if robot in DEMO_ROBOTS:
        return demo_trial(variant, mode, plan_path, out, save_trace, robot, attrs, abort)
    import robot as robot_mod
    import utils
    scheme, beta, kp_s, kd_s = parse_variant(variant, robot)

    # Hooks (process-local): remember the live Robot (for the simulation time) and scale baseline gains.
    if not hasattr(robot_mod.Robot, '_bench_orig_init'):
        robot_mod.Robot._bench_orig_init = robot_mod.Robot.__init__
        robot_mod.Robot._bench_orig_setup = robot_mod.Robot._setup_clf_matrices

        def init(self, *a, **k):
            robot_mod.Robot._bench_orig_init(self, *a, **k)
            robot_mod._BENCH_LATEST = self
        robot_mod.Robot.__init__ = init
        robot_mod.Robot._bench_orig_initsim = robot_mod.Robot.initialize_simulation_state

    from planning.robot_mjtrajopt import START_SETTLE
    P0 = np.load(plan_path)

    def initsim(self):   # robots with a settled benchmark start begin at the plan's first state (exactly)
        robot_mod.Robot._bench_orig_initsim(self)
        if self.model_name in START_SETTLE:
            import mujoco
            self.data.qpos[:] = P0['qpos'][0]
            self.data.qvel[:] = 0.0
            self.data.time = 0.0
            mujoco.mj_forward(self.model, self.data)
    robot_mod.Robot.initialize_simulation_state = initsim
    if robust:
        raise SystemExit('robustness conditions (planning/robustness.py) are not on this branch')

    weights = qp_weight_scales(variant)

    def setup(self):   # Kp scaled, Kd = 2 sqrt(Kp) scaled (all controllers, incl. ID-CLF-QP's task-space PD); QP weights
        for k_, v_ in attrs.items():
            setattr(self, k_, v_)
        if (kp_s, kd_s) != (1.0, 1.0):
            self.Kp = self.Kp * kp_s
            self.Kd = 2 * np.sqrt(self.Kp) * kd_s
        for attr, f in weights.items():
            setattr(self, attr, getattr(self, attr) * f)
        for tok in variant.split(' '):
            if tok == 'fullid':
                self.full_id = True
            elif tok == 'dobm':
                self.dob_matched = True
            elif tok == 'dobraw':
                self.dob_raw = True
            elif tok.startswith('dob'):
                self.dob_tau = float(tok[3:]) / 1e3
            elif tok.startswith('unact'):
                self.reg_unact = float(tok[5:])
            elif tok.startswith('actslack'):
                self.act_slack = float(tok[8:])
            elif tok in ('cons', 'conseq', 'conssoft', 'stops'):
                self.model_constraints = {'cons': 'ineq', 'conseq': 'eq', 'conssoft': 'soft', 'stops': 'stops'}[tok]
        robot_mod.Robot._bench_orig_setup(self)
    patched = ((kp_s, kd_s) != (1.0, 1.0) or weights or attrs
               or any(t == 'fullid' or t in ('cons', 'conseq', 'conssoft', 'stops') or t.startswith(('dob', 'unact', 'actslack')) for t in variant.split(' ')))
    robot_mod.Robot._setup_clf_matrices = setup if patched else robot_mod.Robot._bench_orig_setup

    P = np.load(plan_path)
    pt, Tend = P['t'], float(P['t'][-1])
    ncol = P['x_plan'].shape[1]              # 3, or 15 on myohand5 (five stacked tips)
    interp = lambda key, s: np.array([np.interp(s, pt, P[key][:, j]) for j in range(ncol)])  # noqa: E731
    from planning.metrics import tip_dist
    first = {}

    far = {'since': None}

    def now():
        r_ = robot_mod._BENCH_LATEST
        tt = r_.data.time
        s_ = tt - first.setdefault('t0', tt)
        if abort is not None:   # early stop: hopeless runs (diverging / lost) are cut and scored as failed
            e_ = np.linalg.norm(r_.data.site(r_.task_site_name).xpos - interp('x_plan', s_))
            if e_ > abort[0]:
                far['since'] = s_ if far['since'] is None else far['since']
                if s_ - far['since'] > abort[1]:
                    raise RuntimeError(f'aborted: more than {1e3 * abort[0]:.0f} mm off for {abort[1]:g} s')
            else:
                far['since'] = None
        return s_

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
                                        model_name=robot, sim_duration=Tend, beta=beta, log_qpos=log_qpos)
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
    if stop:   # failed run (diverged or aborted): never rank it above the abort distance
        floor = abort[0] if abort is not None else 0.25
        for k_ in ('plan_mean', 'plan_p95', 'plan_max', 'desired_mean'):
            if k_ in res:
                res[k_] = max(res[k_], floor)
        res['failed'] = True
    return res


def fmt(name, r):
    return (f"{name:28s} vs plan mean {1e3 * r['plan_mean']:6.1f}  p95 {1e3 * r['plan_p95']:6.1f}  max {1e3 * r['plan_max']:6.1f}"
            f" | vs desired mean {1e3 * r.get('desired_mean', np.nan):6.1f} | accel {r['acc_rms']:5.2f}"
            f" | holds<2mm {r.get('holds_within_2mm', 0)}/{len(r.get('hold_final', []))} {r.get('stop', '')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('plan')
    ap.add_argument('variants', nargs='*', default=None, help='default: default_variants(robot)')
    ap.add_argument('--robot', default=None, help="default: the plan file's robot, else spirob_horz")
    ap.add_argument('--modes', nargs='*', default=['track'], choices=['track', 'set'])
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--log-qpos', action='store_true')
    ap.add_argument('--no-trace', action='store_true', help='write only results.json (no per-run trace .npz)')
    ap.add_argument('--merge', action='store_true', help='add these variants to an existing results.json instead of replacing it')
    ap.add_argument('--abort', type=float, nargs=2, default=None, metavar=('DIST_M', 'TIME_S'),
                    help='stop a run once the tip stays more than DIST_M from the reference for TIME_S (scored as failed)')
    ap.add_argument('--robust', default=None, help='robustness condition (planning/robustness.py CONDITIONS)')
    ap.add_argument('--set-attr', action='append', default=[], metavar='NAME=VALUE',
                    help='override a robot attribute for all controllers (python literal), e.g. passive_sign=-1')
    ap.add_argument('--out', default=os.environ.get('RUN_DIR', '.'))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import ast
    def lit(v):   # python literal, else a plain string (so shell quoting does not matter)
        try:
            return ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return v
    attrs = {kv.split('=', 1)[0]: lit(kv.split('=', 1)[1]) for kv in a.set_attr}
    P = np.load(a.plan)
    if a.robot is None:
        a.robot = str(P['robot']) if 'robot' in P else 'spirob_horz'
    a.variants = a.variants or default_variants(a.robot)
    for v in a.variants:
        parse_variant(v, a.robot)   # fail early on a typo
    plan_self = score(P['t'], P['x_plan'], P['t'], P['x_plan'], P['t'], P['xd'])
    print(f'{a.plan} ({a.robot}): {P["t"][-1]:.1f} s\n' + fmt('(plan itself)', plan_self), flush=True)
    t0, res = time.time(), {}
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(trial, (v, m, a.plan, out, a.log_qpos, not a.no_trace, a.robot, attrs, a.abort, a.robust)): (v, m) for m in a.modes for v in a.variants}
        for f in as_completed(futs):
            v, m = futs[f]
            res[f'{m}:{v}'] = f.result()
            print(f'[{time.time() - t0:4.0f}s] ' + fmt(f'{m}:{v}', res[f'{m}:{v}']), flush=True)
    print('\nsummary (mm; accel = tip acceleration RMS, m/s^2)')
    print(fmt('(plan itself)', plan_self))
    for m in a.modes:
        for v in a.variants:
            print(fmt(f'{m}:{v}', res[f'{m}:{v}']))
    if a.merge and (out / 'results.json').exists():
        old = json.load(open(out / 'results.json'))
        old['results'].update(res)
        res = old['results']
    json.dump(dict(plan=str(Path(a.plan).resolve()), robot=a.robot, robot_attrs=attrs, robust=a.robust, plan_self=plan_self, results=res), open(out / 'results.json', 'w'), indent=1)
    print(f'wrote {out / "results.json"}')


if __name__ == '__main__':
    main()
