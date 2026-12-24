"""Offline mjtrajopt plan of a feasible SpiRob tip trajectory that follows a desired path as closely as the plant
allows. Receding windows, all offline: optimise WINDOW s of tendon commands (knots every KNOT_DT s) with CEM to
minimise the tip's distance to the desired path (plus a small command-rate term), commit the first COMMIT s, and
restart from the committed state with the shifted solution as the initial mean. The planner sees the desired
path's future within each window (preview). The committed commands are then rerun open loop from x0 to confirm
the plan reproduces exactly.

Desired path: planning/paths/<name>.npz (gen_paths.py) or a run.py CSV recording (sim_time, xd_log); zero-order hold.
Output (RUN_DIR or --out): plan.npz with t, u (tendon commands), x_plan (tip), v_plan, a_plan, xd, qpos, plus
per-window logs.

Usage (repo root): uv run python -u planning/plan_path.py PATH.npz|CSV [--robot NAME] [--t-end S] [--pop 64] [--iters 12] [--threads 8]
"""
import argparse
import os
import time
from pathlib import Path

import mujoco
import numpy as np
from mjtrajopt import CEMCfg, Knots, Sim, cem

import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # noqa: E702
from planning.robot_mjtrajopt import TIP, make  # noqa: E402

CONTROL_DT, WINDOW, COMMIT, KNOT_DT = 0.02, 2.0, 1.0, 0.2
W_RATE = 1e-3          # command-rate weight (per (unit/s)^2 on SpiRob's 1.8-wide input range), small: shaping only
REF_RANGE = 1.8        # SpiRob's input range; sigma0, sigma_min and W_RATE scale with each robot's range relative to it


def load_path(path):
    """Desired path (t, xd): a planning/paths/*.npz from gen_paths.py, or a run.py CSV recording."""
    if str(path).endswith('.npz'):
        z = np.load(path)
        return z['t'] - z['t'][0], z['xd']
    import json
    csv = path
    import pandas as pd
    d = pd.read_csv(csv, comment='#')
    t = d.sim_time.values - d.sim_time.values[0]
    return t, np.array([json.loads(s) for s in d.xd_log])


def zoh(t_query, t, x):
    i = np.clip(np.searchsorted(t, t_query, side='right') - 1, 0, len(t) - 1)
    return x[i]


def tips_from_states(system, X):
    """Tip positions recomputed from FULLPHYSICS states (sensordata lags one substep)."""
    m = system.model
    d = mujoco.MjData(m)
    sid = m.sensor(TIP).id
    adr = m.sensor_adr[sid]
    out = np.empty((len(X), 3))
    for i, x in enumerate(X):
        system.set_state(d, x, forward=True)
        out[i] = d.sensordata[adr:adr + 3]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path')
    ap.add_argument('--t-end', type=float, default=None, help='plan only up to this time (s)')
    ap.add_argument('--pop', type=int, default=64)
    ap.add_argument('--iters', type=int, default=12)
    ap.add_argument('--robot', default=None, help='robot (default: the path file\'s robot, else spirob_horz)')
    ap.add_argument('--sigma0', type=float, default=0.4, help='CEM initial std on SpiRob\'s input range (scaled per robot)')
    ap.add_argument('--input-fraction', type=float, default=1.0,
                    help='plan within this fraction of each input limit (as tools/refpaths.py does; helix uses 0.35)')
    ap.add_argument('--window', type=float, default=WINDOW, help='optimised window (s)')
    ap.add_argument('--commit', type=float, default=COMMIT, help='committed part of each window (s); short = closer to receding-horizon MPC')
    ap.add_argument('--knot-dt', type=float, default=KNOT_DT)
    ap.add_argument('--w-vel', type=float, default=0.0,
                    help='tip-velocity penalty weight (per (m/s)^2; 1e-4 makes 1 m/s cost as much as 10 mm of error)')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    out = Path(a.out or os.environ.get('RUN_DIR', '.'))
    out.mkdir(parents=True, exist_ok=True)

    rt, rxd = load_path(a.path)
    T = float(rt[-1] if a.t_end is None else min(a.t_end, rt[-1]))
    if a.robot is None:
        z = np.load(a.path) if str(a.path).endswith('.npz') else {}
        a.robot = str(z['robot']) if 'robot' in z else 'spirob_horz'
    system, controls, x0 = make(a.robot, control_dt=CONTROL_DT)
    nu = len(controls.u_hold())
    if a.input_fraction < 1.0:   # budget around zero, like tools/sampled_setpoints.Sim (ulo/uhi)
        lim = np.maximum(np.abs(controls.bounds.lo), np.abs(controls.bounds.hi))
        controls.bounds = type(controls.bounds)(np.maximum(controls.bounds.lo, -a.input_fraction * lim),
                                                np.minimum(controls.bounds.hi, a.input_fraction * lim))
        controls.hold = np.clip(controls.hold, controls.bounds.lo, controls.bounds.hi)
    scale = (controls.bounds.hi - controls.bounds.lo) / REF_RANGE      # (nu,): 1 for SpiRob
    n_win, n_com = int(round(a.window / CONTROL_DT)), int(round(a.commit / CONTROL_DT))
    N_total = int(np.floor(T / CONTROL_DT))
    kn = Knots.for_horizon(a.window, CONTROL_DT, knot_dt=a.knot_dt, basis='linear')
    tip = lambda S: system.sensors.get(S, TIP)  # noqa: E731

    U_all = np.empty((0, nu))
    x, k0, mean, wlog = x0.copy(), 0, None, []
    t0 = time.time()
    with Sim(system, controls, nthread=a.threads) as sim:
        _, w = sim.initial(x0)
        while k0 < N_total:
            tq = (k0 + np.arange(n_win + 1)) * CONTROL_DT
            xd_w = zoh(tq, rt, rxd)                                       # (n_win+1, 3)
            valid = (tq <= T)[None, :]

            def score(X, S, U, K):
                e = np.linalg.norm(tip(S) - xd_w[None], axis=-1)              # (B, n_win+1)
                track = (e ** 2 * valid).sum(1) / valid.sum()
                du = np.diff(np.concatenate([np.broadcast_to(controls.hold, (len(U), 1, nu)), U], 1), axis=1) / CONTROL_DT / scale
                cost = track + W_RATE * (du ** 2).mean((1, 2))
                if a.w_vel > 0:
                    vel = np.diff(tip(S), axis=1) / CONTROL_DT
                    cost = cost + a.w_vel * (vel ** 2).sum(-1).mean(1)
                return cost, {'err': np.sqrt(track), 'success': np.sqrt(track) < 0.005}

            cfg = CEMCfg(pop=a.pop, iters=a.iters, sigma0=a.sigma0 * scale, sigma_min=0.02 * scale, seed=k0)
            seeds = np.stack([np.tile(controls.hold, (kn.n_knots, 1))] + ([mean] if mean is not None else []))
            res = cem(sim, score, x, w, kn, cfg, seeds=seeds, verbose=False)
            n_keep = min(n_com, N_total - k0)
            Uc = res['u'][:n_keep]
            tr = sim.run(x, Uc, w)
            x, w = tr.x[-1].copy(), tr.warm[-1].copy()
            controls.hold = Uc[-1].copy()                                 # next window starts from this command
            U_all = np.vstack([U_all, Uc])
            # next initial mean: the unused tail of this solution, extended with its last knot
            shift = max(1, int(round(a.commit / a.knot_dt)))
            mean = np.vstack([res['knots'][shift:], np.repeat(res['knots'][-1:], shift, 0)])[:kn.n_knots]
            e_c = np.linalg.norm(tips_from_states(system, tr.x) - zoh((k0 + np.arange(n_keep + 1)) * CONTROL_DT, rt, rxd), axis=1)
            wlog.append((k0 * CONTROL_DT, float(res['metrics']['err']), float(e_c.mean())))
            print(f'[{time.time()-t0:6.0f}s] t {k0*CONTROL_DT:5.1f}-{(k0+n_keep)*CONTROL_DT:5.1f}  window rms err '
                  f'{1e3*res["metrics"]["err"]:5.1f} mm  committed mean err {1e3*e_c.mean():5.1f} mm  u_end {np.round(Uc[-1], 2)}', flush=True)
            k0 += n_keep

        controls.hold = U_all[0].copy()
        _, w0 = sim.initial(x0, U_all[0])
        full = sim.run(x0, U_all, w0)
    # The chained windows used the committed warm starts; the single rerun should reproduce them.
    xs = tips_from_states(system, full.x)
    t = np.arange(len(xs)) * CONTROL_DT
    v = np.gradient(xs, t, axis=0)
    acc = np.gradient(v, t, axis=0)
    xd = zoh(t, rt, rxd)
    e = np.linalg.norm(xs - xd, axis=1)
    np.savez(out / 'plan.npz', robot=a.robot, input_fraction=a.input_fraction, w_vel=a.w_vel, window=a.window, commit=a.commit, knot_dt=a.knot_dt, t=t, u=U_all, x_plan=xs, v_plan=v, a_plan=acc, xd=xd,
             qpos=full.x[:, 1:1 + system.model.nq], windows=np.array(wlog), x0=x0, control_dt=CONTROL_DT)
    print(f'\nplan {t[-1]:.1f} s in {time.time()-t0:.0f} s: tip vs desired mean {1e3*e.mean():.1f} mm, p95 '
          f'{1e3*np.percentile(e, 95):.1f}, max {1e3*e.max():.1f}; rerun vs chained committed err '
          f'{1e3*abs(e.mean() - np.mean([w_[2] for w_ in wlog])):.2f} mm (mean diff)')
    print(f'saved {out / "plan.npz"}')


if __name__ == '__main__':
    main()
