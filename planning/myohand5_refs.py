"""Whole-hand references for the five-fingertip MyoHand (myohand5) trajectory trials, reachable by construction.

Each reference is what the hand itself does, open loop, under a smooth muscle-excitation schedule: from the demo's
settled start (zero excitation), minimum-jerk blends of the excitation vector from one posture's constant excitation to
the next (LEG_S each, then HOLD_S at the posture). The five fingertip paths are recorded every 10 ms and written in
plan format (x_plan = the 15 stacked tip coordinates, thumb/index/middle/ring/little), so they are mutually consistent
and dynamically feasible on the same plant, muscles, contacts and sag included. Tracking them asks a controller to
reproduce a motion the hand can make; it does not say the controller's own posture choice will find it.

Postures: constant excitations of 1-4 random muscles at 0.1-1.0 held 4 s from the settled start, kept when the tips
have settled (mean tip speed < 1 mm/s) and moved 20-120 mm (mean over tips). Tuning and held-out references draw from
disjoint halves of the pool. Consecutive postures in a reference are 20-110 mm apart (mean over tips). One extra tuning
reference, 'paper', blends through the paper's set-point postures (sequence_targets.SEQUENCE_TARGETS['myohand5'],
excitations from ~/scratch/tendon_clf/myohand/targets.json, reference postures 2, 4, 7, 5, 2).

Usage (repo root): uv run python -u planning/myohand5_refs.py [--seed 0]
Writes results/planning/myohand5/plans/{tuning,heldout}/direct/*.npz and postures.npz.
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
from planning.layout import robot_dir  # noqa: E402

LEG_S, HOLD_S, START_HOLD_S, DT_REC = 2.5, 1.0, 1.0, 0.01
N_POOL, N_TUNING, N_HELDOUT, LEGS = 48, 6, 8, 4
TARGETS_JSON = Path.home() / 'scratch' / 'tendon_clf' / 'myohand' / 'targets.json'
PAPER_POSTURES = (2, 4, 7, 5, 2)


def plant():
    import sequence_demo_robots as sdr
    with contextlib.redirect_stdout(io.StringIO()):
        hx = sdr.make('myohand5')[0]
    return hx


def settle_pose(hx, q0, u, hold=4.0):
    m = hx.m
    d = mujoco.MjData(m)
    d.qpos[:] = q0
    d.act[:] = hx.act0
    d.ctrl[:] = u
    for _ in range(round(hold / hx.dt)):
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    jp, sp = np.zeros((3, m.nv)), 0.0
    for sid in hx.sites:
        mujoco.mj_jacSite(m, d, jp, None, sid)
        sp += np.linalg.norm(jp @ d.qvel) / len(hx.sites)
    return d.site_xpos[hx.sites].copy(), sp


def pool(hx, q0, tips0, rng):
    nu = hx.m.nu
    U, T = [], []
    tried = 0
    while len(U) < N_POOL:
        tried += 1
        u = np.zeros(nu)
        idx = rng.choice(nu, rng.integers(1, 5), replace=False)
        u[idx] = rng.uniform(0.1, 1.0, len(idx))
        tips, sp = settle_pose(hx, q0, u)
        move = np.linalg.norm(tips - tips0, axis=1).mean()
        if sp < 1e-3 and 0.02 <= move <= 0.12:
            U.append(u)
            T.append(tips)
    print(f'posture pool: kept {len(U)} of {tried}', flush=True)
    return np.array(U), np.array(T)


def chain(T, idx, rng, n):
    """n postures from idx, consecutive ones 20-110 mm apart (mean over tips); the first is any."""
    for _ in range(2000):
        seq = [rng.choice(idx)]
        ok = True
        for _ in range(n - 1):
            cand = [j for j in idx if j != seq[-1]
                    and 0.02 <= np.linalg.norm(T[j] - T[seq[-1]], axis=1).mean() <= 0.11]
            if not cand:
                ok = False
                break
            seq.append(rng.choice(cand))
        if ok:
            return seq
    raise RuntimeError('no posture chain found')


def record(hx, U_seq):
    """Open-loop run from the settled start through the excitations U_seq; tips every DT_REC s."""
    m = hx.m
    d = mujoco.MjData(m)
    d.qpos[:] = hx.q0
    d.qvel[:] = 0.0
    d.act[:] = hx.act0                       # the demo's settled state exactly
    mujoco.mj_forward(m, d)
    nu = m.nu
    sched = [(np.zeros(nu), np.zeros(nu), START_HOLD_S)]
    prev = np.zeros(nu)
    for u in U_seq:
        sched += [(prev, u, LEG_S), (u, u, HOLD_S)]
        prev = u
    every = round(DT_REC / hx.dt)
    X, step = [], 0
    for a, b, dur in sched:
        n = round(dur / hx.dt)
        for k in range(n):
            s = k / n
            s = s ** 3 * (10 - 15 * s + 6 * s * s)   # minimum-jerk blend of the excitation
            d.ctrl[:] = a + s * (b - a)
            mujoco.mj_step(m, d)
            step += 1
            if step % every == 0:
                mujoco.mj_kinematics(m, d)
                X.append(d.site_xpos[hx.sites].ravel().copy())
    X = np.vstack([hx.tips0.ravel()[None], np.array(X)])
    t = DT_REC * np.arange(len(X))
    return t, X


def write(path, hx, t, X):
    v = np.gradient(X, t, axis=0)
    acc = np.gradient(v, t, axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, robot='myohand5', planner='direct', t=t, x_plan=X, v_plan=v, a_plan=acc, xd=X, qpos=hx.q0[None],
             control_dt=DT_REC)
    sp = np.linalg.norm(v.reshape(len(t), 5, 3), axis=2).mean(axis=1)
    span = 1e3 * np.linalg.norm(X.reshape(len(t), 5, 3) - X[0].reshape(5, 3), axis=2).mean(axis=1).max()
    print(f'{path.parent.parent.name}/{path.stem}: {t[-1]:.1f} s, max mean-tip distance from start {span:.0f} mm, '
          f'mean-tip speed max {1e3 * sp.max():.0f} mm/s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    hx = plant()
    hx.q0 = hx.d.qpos.copy()
    hx.act0 = hx.d.act.copy()
    hx.tips0 = hx.d.site_xpos[hx.sites].copy()
    U, T = pool(hx, hx.q0, hx.tips0, rng)
    perm = rng.permutation(len(U))
    tune_idx, held_idx = list(perm[:len(U) // 2]), list(perm[len(U) // 2:])
    base = robot_dir('myohand5') / 'plans'
    robot_dir('myohand5').mkdir(parents=True, exist_ok=True)
    np.savez(robot_dir('myohand5') / 'postures.npz', U=U, tips=T, tuning=tune_idx, heldout=held_idx, seed=a.seed)
    for name, idx, n in (('tuning', tune_idx, N_TUNING), ('heldout', held_idx, N_HELDOUT)):
        for i in range(n):
            seq = chain(T, idx, rng, LEGS)
            t, X = record(hx, U[seq])
            write(base / name / 'direct' / f'wp{i}.npz', hx, t, X)
    # the paper's set-point postures, blended
    tj = json.loads(TARGETS_JSON.read_text())['targets']
    t, X = record(hx, np.array([tj[p]['u'] for p in PAPER_POSTURES]))
    write(base / 'tuning' / 'direct' / 'paper.npz', hx, t, X)


if __name__ == '__main__':
    main()
