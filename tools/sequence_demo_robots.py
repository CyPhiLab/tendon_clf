#!/usr/bin/env python3
"""Set-point sequence and ablation runs for helix9 and the MyoHand, through their demo loops.

These two robots were tuned in helix9/demo.py and myohand/demo.py (mj_forward before every controller call, so each
controller sees the current state's dynamics terms; every run starts from the robot settled at zero input). This
script runs the paper's set-point sequence (sequence_targets.SEQUENCE_TARGETS, SEQUENCE_HOLD_SECONDS per point) in
the same loops and writes what tools/sequence_benchmark.py and tools/ablation_study.py read:
  results/<robot>/<control>/sequence_<control>.csv     (--controllers)
  results/ablation/<robot>_<variant>.json              (--variants, ID-CLF-QP with one ingredient changed)

Baselines use the gains chosen in the tuning sweeps (TUNED below); ours uses robot.py.

Usage (repo root):
  uv run python -u tools/sequence_demo_robots.py --robots helix9 myohand --controllers all
  uv run python -u tools/sequence_demo_robots.py --robots helix9 myohand --variants ours full_id beta0 no_clf ...
"""
import argparse
import contextlib
import io
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
from sequence_targets import SEQUENCE_HOLD_SECONDS, SEQUENCE_TARGETS  # noqa: E402

# control scheme (results/ folder name) -> demo controller name
SCHEMES = {'clf_qp': 'clfqp', 'id_clf_qp': 'id-clf-qp', 'impedance': 'ic', 'uosc': 'uic', 'impedance_QP': 'icqp'}
# Baseline gains chosen by the tuning sweeps (2026-12-18): helix9 on 8 of helix9/suite.py's 42 cases, MyoHand on 8 of
# its 24 index-fingertip reach cases. kd multiplies 2 sqrt(Kp); w, lq, lu, e are reg_task_acc, reg_qdd, reg_u, e.
# MyoHand's IC-QP was tuned with the implicit mass, since removed from the repo.
TUNED = {
    'helix9': {'impedance': dict(Kp=20, kd=1.4), 'uosc': dict(Kp=5, kd=0.5),
               'impedance_QP': dict(Kp=600, w=50, lq=0.02, lu=1.5),
               # CLF-QP over u, from the same helix9 sweep (~/scratch/tendon_clf/tune/final_cfg.txt clfqpu-tuned); the
               # form over mu had Kp 300, e 0.4.
               'clf_qp': dict(Kp=300, e=0.04, w=5000)},
    'myohand': {'impedance': dict(Kp=400, kd=3), 'uosc': dict(Kp=400, kd=3),
                'impedance_QP': dict(Kp=100, w=500, lq=0.02, lu=2), 'clf_qp': dict(Kp=100, e=0.5)},
    # Five-fingertip MyoHand: picks of the five-tip sweep (~/scratch/tendon_clf/myohand/RESULTS.md, 2026-12-18; final
    # table ~/runs/tendon_clf/20261218-152320-myohand5-tune-final), 16 tuning cases of 48. clf_qp is CLF-QP over u.
    'myohand5': {'impedance': dict(Kp=3200, kd=3), 'uosc': dict(Kp=3200, kd=3),
                 'impedance_QP': dict(Kp=400, w=5000, lq=0.02, lu=2), 'clf_qp': dict(Kp=800, e=8, w=20000)},
}
# Robots whose CLF-QP baseline is solved over u (controllers/clf_qp_u.py): the form over mu is infeasible at nearly
# every step on these over-actuated, pull-only robots and applies zero input.
CLF_QP_OVER_U = ('myohand5', 'helix9')
ATTR = dict(w='reg_task_acc', lq='reg_qdd', lu='reg_u', e='e')


def _module(name, path):
    """Import a demo file under its own name (both are called demo.py)."""
    import importlib.util
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def demo_name(robot, control):
    """The demo loop's controller name for a control scheme (results/ folder name) on this robot."""
    if control == 'clf_qp' and robot in CLF_QP_OVER_U:
        return 'clfqp-u'
    return SCHEMES[control]


def make(robot):
    with contextlib.redirect_stdout(io.StringIO()):
        if robot == 'helix9':
            demo = _module('helix9_demo', ROOT / 'helix9' / 'demo.py')
            hx = demo.Helix(dict(demo.DEFAULT_ROBOT))
            hx.settle()
            return hx, (lambda name: hx.step(name)), (lambda: hx.fails)
        if robot in ('myohand', 'myohand5'):
            demo = _module('myohand_demo', ROOT / 'myohand' / 'demo.py')
            hx = demo.Hand() if robot == 'myohand' else demo.Hand5()
            hx.settle()
            return hx, (lambda name: hx.step(name)), (lambda: hx.fails)
    raise ValueError(robot)


def apply_tuned(r, kv):
    if 'Kp' in kv:
        r.Kp = float(kv['Kp'])
    r.Kd = kv.get('kd', 1.0) * 2.0 * np.sqrt(r.Kp)
    for k, a in ATTR.items():
        if k in kv:
            setattr(r, a, float(kv[k]))
    r._setup_clf_matrices()


def simulate(robot, control, overrides=None, qpos_every=None):
    """One sequence run. Returns (t, x, xd, qvel, mean controller ms, qp failures, error or None).
    With qpos_every (s), simulate.qpos holds (time, qpos) samples at that interval (for renders)."""
    hx, step, fails = make(robot)
    name = demo_name(robot, control)
    r = hx.robots[name]
    if control in TUNED.get(robot, {}):
        apply_tuned(r, TUNED[robot][control])
    for k, v in (overrides or {}).items():
        if k == 'reg_task_acc_scale':
            r.reg_task_acc = v * r.reg_task_acc
        elif k == 'reg_u_tuned':
            r.reg_u = r.reg_u_tuned
        else:
            setattr(r, k, v)
    r._setup_clf_matrices()
    targets = SEQUENCE_TARGETS[robot]
    dt = hx.dt
    n = int(round(len(targets) * SEQUENCE_HOLD_SECONDS / dt))
    every = 5
    T, X, XD, QV, ms, VV = [], [], [], [], [], []
    QP = []
    q_every = int(round(qpos_every / dt)) if qpos_every else 0
    err = None
    for k in range(n):
        t = k * dt
        xd = targets[min(int(t / SEQUENCE_HOLD_SECONDS), len(targets) - 1)]
        hx.d.mocap_pos[hx.mocap] = xd
        try:
            t0 = time.perf_counter()
            step(name)
            ms.append(time.perf_counter() - t0)
        except Exception as exc:
            err = f'{type(exc).__name__} at t = {t:.3f} s: {exc}'
            break
        x = hx.tip()
        if not np.all(np.isfinite(x)) or np.linalg.norm(x - np.ravel(xd)) > 2.0:
            err = f'diverged at t = {t:.3f} s'
            break
        if q_every and k % q_every == 0:
            QP.append((t, hx.d.qpos.copy()))
        if k % every == 0:
            T.append(t); X.append(x); XD.append(np.ravel(xd).astype(float)); QV.append(hx.d.qvel.copy())
            # (myohand5: x and xd are the 15 stacked tip coordinates)
            v = hx.info.get('V')
            VV.append(np.nan if v is None else float(v))
    simulate.V = np.array(VV)
    simulate.qpos = QP
    simulate.hx = hx
    return np.array(T), np.array(X), np.array(XD), np.array(QV), 1e3 * float(np.mean(ms)) if ms else np.nan, fails(), err


def write_csv(robot, control):
    t, x, xd, qv, ms, nfail, err = simulate(robot, control)
    path = ROOT / 'results' / robot / control / f'sequence_{control}.csv'
    if err:
        # like run_all.py: a run that stops early writes no CSV, so the table reads it as failed
        path.unlink(missing_ok=True)
        return f'{robot} {control}: {err} (no CSV)'
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        f.write(f'# ===== {robot} {control} set-point sequence (tools/sequence_demo_robots.py) =====\n')
        f.write(f'# control_time,{ms / 1e3:.6f}\n# qp_failures,{nfail}\n')
        f.write('time,lyapunov_V,x_log,xd_log,' + ','.join(f'qvel{i}' for i in range(qv.shape[1])) + '\n')
        V = simulate.V
        for i in range(len(t)):
            f.write(f'{t[i]:.4f},{V[i]:.6g},"{json.dumps(x[i].round(7).tolist())}","{json.dumps(xd[i].tolist())}",'
                    + ','.join(f'{v:.6g}' for v in qv[i]) + '\n')
    return f'{robot} {control}: {len(t)} rows, {ms:.2f} ms/step, qp failures {nfail}' + (f', {err}' if err else '')


def write_ablation(robot, variant):
    import ablation_study as ab
    import sequence_benchmark as sb
    overrides = ab.VARIANTS[variant][1]
    t, x, xd, qv, ms, nfail, err = simulate(robot, 'id_clf_qp', overrides)
    rec = dict(robot=robot, variant=variant, overrides=overrides, qp_failures=nfail,
               sim_time=float(t[-1]) if len(t) else 0.0, loop='demo (tools/sequence_demo_robots.py)')
    full = len(t) and t[-1] >= len(SEQUENCE_TARGETS[robot]) * SEQUENCE_HOLD_SECONDS - 0.1
    if err and not full:
        rec['error'] = err
    else:
        rec['finite'] = True
        sb.ROBOTS = [(robot, robot)]
        m = sb.hold_metrics(dict(t=t, x=x, xd=xd, qd=qv[:, sb.hinge_dofs(robot)]))[:4]
        rec['points'] = [dict(err_mm=float(r[0]), qd_mrad=float(1e3 * r[2]), settle_s=float(r[1]),
                              rate_mm_s=float(1e3 * r[4]), drift_mm_s=float(1e3 * r[5]),
                              converged=bool(r[0] <= 1e3 * sb.CONV_ERR and r[5] < sb.CONV_RATE), wobble_mm=float(1e3 * r[6]),
                              converged_rate=bool(r[0] <= 1e3 * sb.CONV_ERR and r[4] < sb.CONV_RATE)) for r in m]
    out = ROOT / 'results' / 'ablation' / f'{robot}_{variant}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    conv = sum(p['converged'] for p in rec.get('points', []))
    return f'{robot} {variant}: ' + (rec.get('error') or f'{conv}/4 converged, qp failures {nfail}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--robots', nargs='+', default=['helix9', 'myohand5'], choices=['helix9', 'myohand', 'myohand5'])
    ap.add_argument('--controllers', nargs='*', default=[])
    ap.add_argument('--variants', nargs='*', default=[])
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    ctrls = list(SCHEMES) if a.controllers == ['all'] else a.controllers
    jobs = [(write_csv, r, c) for r in a.robots for c in ctrls] + [(write_ablation, r, v) for r in a.robots
                                                                    for v in a.variants]
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(fn, r, x) for fn, r, x in jobs]
        for f in as_completed(futs):
            print(f.result(), flush=True)


if __name__ == '__main__':
    main()
