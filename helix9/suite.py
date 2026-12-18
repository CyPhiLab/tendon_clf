#!/usr/bin/env python3
"""helix9 test suite: large, fast moves across the reachable workspace, with long holds.

Why: the 3 cm steps and 4 cm circle near the rest pose missed what a person dragging the target sees (IC overshooting
and then bursting: a cable slams to full pull while the target is still). This suite uses targets the robot can hold
(the tip's rest position under a constant set of cable tensions), reached by large moves from the settled start.

Cases (fixed; targets in suite_targets.json, made once with --make-targets):
  s<i>   target i, instant step at t = 1 s, then a 10 s hold
  r<i>   target i, straight-line ramp from the start tip over 0.6 s (smoothstep, ~30-60 cm/s peak), then a 10 s hold
  drag1, drag2   two manual drags logged on the simulated demo (suite_drags.npz; drag1 recorded under IC, drag2 under
                 ID-CLF-QP), the final target held for 10 s
Metrics per run (move end = when the target stops; e = tip-to-target distance, mm):
  final    mean e over the last 1 s
  settle   s after the move end until e enters final + 3 mm and stays there (nan: never)
  peak     max e after the move end once e first drops below 10 mm (overshoot or later bursts; nan: never < 10 mm)
  late     max e from move end + 3 s to the end
  bursts   times e rises above final + 5 mm after having been below final + 2 mm (from the move end)
  speed    rms tip speed from move end + 3 s (mm/s)
  fullpull fraction of ticks with any cable at >= 98% of full pull
  div      the run blew up (e > 0.5 m or NaN)

Usage:
  python helix9/suite.py --list
  python helix9/suite.py --run OUTDIR [--controllers ic id-clf-qp ...] [--cases s0 r0 ...] [--workers 8]
  python helix9/suite.py --summary OUTDIR                 table + error-grid figure (OUTDIR/grid.png)
  python helix9/suite.py --view CASE [--controller id-clf-qp]   watch a case live in the viewer (Space pauses)
Every run uses robot.py's helix9 defaults (Kp 90, the working robot's springs and damping, ID-CLF-QP's settings).
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import demo  # noqa: E402

ROBOT = dict(demo.DEFAULT_ROBOT)
T_MOVE, T_RAMP, T_HOLD = 1.0, 0.6, 10.0
TARGETS = HERE / 'suite_targets.json'
DRAGS = HERE / 'suite_drags.npz'
SUITE_CTRLS = ('ic', 'id-clf-qp')
FPS = 30


# ---- targets ---------------------------------------------------------------------------------------------------------
def make_targets(n_candidates=160, n_keep=20, seed=0):
    """Rest tip under random constant tensions (1-3 cables pulled, 0.2-1.9 each), held 12 s from the settled start;
    keep settled ones (tip speed < 0.5 mm/s) at least 5 cm from the start tip, spread over distance and direction."""
    rng = np.random.default_rng(seed)
    hx = demo.Helix(ROBOT)
    hx.settle()
    q0, x0 = hx.d.qpos.copy(), hx.tip()
    cands = []
    for _ in range(n_candidates):
        u = np.zeros(hx.m.nu)
        k = rng.integers(1, 4)
        u[rng.choice(hx.m.nu, k, replace=False)] = -rng.uniform(0.2, 1.9, k)
        hx.d.qpos[:] = q0; hx.d.qvel[:] = 0; hx.d.ctrl[:] = u
        for _ in range(round(12.0 / hx.dt)):
            mujoco.mj_step(hx.m, hx.d)
        mujoco.mj_forward(hx.m, hx.d)
        v = np.linalg.norm(hx.jac() @ hx.d.qvel)
        x = hx.tip()
        if v < 5e-4 and np.linalg.norm(x - x0) > 0.05:
            cands.append((x, u))
    xs = np.array([c[0] for c in cands])
    dist = np.linalg.norm(xs - x0, axis=1)
    # farthest-point sampling in (position) space, seeded with the farthest target: spread over the workspace
    keep = [int(np.argmax(dist))]
    while len(keep) < min(n_keep, len(xs)):
        dmin = np.min(np.linalg.norm(xs[:, None] - xs[keep][None], axis=2), axis=1)
        keep.append(int(np.argmax(dmin)))
    keep.sort(key=lambda i: dist[i])
    out = dict(start_tip=x0.tolist(), robot=ROBOT, n_candidates=n_candidates,
               n_settled_far=len(cands), seed=seed,
               targets=[dict(pos=xs[i].tolist(), u=cands[i][1].tolist(), dist_mm=float(1e3 * dist[i])) for i in keep])
    TARGETS.write_text(json.dumps(out, indent=1))
    print(f'{len(cands)} of {n_candidates} settled > 5 cm away; kept {len(keep)}: distances '
          f'{", ".join(f"{1e3 * dist[i]:.0f}" for i in keep)} mm -> {TARGETS}')


def cases():
    tg = json.loads(TARGETS.read_text())
    cs = {}
    for i, t in enumerate(tg['targets']):
        cs[f's{i}'] = dict(kind='step', goal=np.array(t['pos']), dist_mm=t['dist_mm'])
        cs[f'r{i}'] = dict(kind='ramp', goal=np.array(t['pos']), dist_mm=t['dist_mm'])
    if DRAGS.exists():
        z = np.load(DRAGS)
        for k in z.files:
            path = z[k]
            moved = np.linalg.norm(path - path[-1], axis=1) > 1e-6
            stop = int(np.where(moved)[0][-1]) + 1
            cs[k] = dict(kind='drag', path=path, stop=stop, dist_mm=float(1e3 * np.linalg.norm(path[-1] - path[0])))
    return cs


def case_schedule(c, dt, start):
    """Target per tick, and the tick where the target stops."""
    if c['kind'] == 'drag':
        n = c['stop'] + round(T_HOLD / dt)
        path = np.vstack([c['path'][:n], np.repeat(c['path'][-1:], max(0, n - len(c['path'])), 0)])
        return path, c['stop']
    n0, nr = round(T_MOVE / dt), round(T_RAMP / dt)
    if c['kind'] == 'step':
        n = n0 + round(T_HOLD / dt)
        path = np.repeat(start[None], n, 0); path[n0:] = c['goal']
        return path, n0
    n = n0 + nr + round(T_HOLD / dt)
    s = np.clip((np.arange(n) - n0) / nr, 0, 1)
    s = s * s * (3 - 2 * s)
    return start + s[:, None] * (c['goal'] - start), n0 + nr


# ---- one run -----------------------------------------------------------------------------------------------------
def metrics(e, speed, u, lb, dt, stop):
    t = np.arange(len(e)) * dt
    ts = t[stop]
    div = bool(not np.all(np.isfinite(e)) or np.nanmax(e) > 500)
    if div:
        return dict(final=np.nan, settle=np.nan, peak=np.nan, late=np.nan, bursts=-1, speed=np.nan,
                    fullpull=float(np.mean(np.any(u <= 0.98 * lb, axis=1))), div=True)
    final = float(e[t >= t[-1] - 1.0].mean())
    after = np.arange(len(e)) >= stop
    out = np.where(after & (e > final + 3))[0]
    settle = float(t[out[-1]] - ts) if len(out) else 0.0
    if len(out) and out[-1] >= len(e) - round(1.0 / dt):
        settle = np.nan
    below = np.where(after & (e < 10))[0]
    peak = float(e[below[0]:].max()) if len(below) else np.nan
    late_m = t >= ts + 3.0
    bursts, armed = 0, False
    for x in e[after]:
        if x < final + 2:
            armed = True
        elif x > final + 5 and armed:
            bursts += 1; armed = False
    return dict(final=final, settle=settle, peak=peak, late=float(e[late_m].max()), bursts=bursts,
                speed=float(np.sqrt(np.mean(speed[late_m] ** 2))),
                fullpull=float(np.mean(np.any(u <= 0.98 * lb, axis=1))), div=False)


def run_one(args):
    name, ctrl, outdir = args
    c = cases()[name]
    hx = demo.Helix(ROBOT)
    hx.settle()
    path, stop = case_schedule(c, hx.dt, hx.start_tip)
    n = len(path)
    e = np.full(n, np.nan); sp = np.full(n, np.nan); u = np.zeros((n, hx.m.nu))
    every = round(1.0 / (FPS * hx.dt))
    qs, ms = [], []
    t0 = time.time()
    for k in range(n):
        hx.d.mocap_pos[hx.mocap] = path[k]
        u[k] = hx.step(ctrl)
        x = hx.tip()
        e[k] = 1e3 * np.linalg.norm(x - path[k])
        sp[k] = 1e3 * np.linalg.norm(hx.jac() @ hx.d.qvel)
        if k % every == 0:
            qs.append(hx.d.qpos.copy()); ms.append(path[k].copy())
        if not np.isfinite(e[k]) or e[k] > 500:
            break
    met = metrics(e, sp, u, hx.lb, hx.dt, stop)
    met.update(case=name, ctrl=ctrl, kind=c['kind'], dist_mm=c['dist_mm'], fails=hx.fails, wall_s=time.time() - t0)
    d = round(0.01 / hx.dt)
    np.savez_compressed(Path(outdir) / f'{name}__{ctrl}.npz', e=e[::d].astype(np.float32), u=u[::d].astype(np.float32),
                        speed=sp[::d].astype(np.float32), qpos=np.array(qs), mocap=np.array(ms), stop_s=stop * hx.dt,
                        fps=FPS, meta=np.array(json.dumps(met)))
    print(f'{name:8s} {ctrl:9s} ' + ('DIVERGED' if met['div'] else
          f'final {met["final"]:6.1f}  settle {met["settle"]:5.2f}  peak {met["peak"]:6.1f}  late {met["late"]:6.1f}  '
          f'bursts {met["bursts"]:2d}') + f'  ({met["wall_s"]:.0f} s)', flush=True)
    return met


# ---- summary -------------------------------------------------------------------------------------------------------
def summary(outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    runs = [json.loads(str(np.load(f)['meta'])) for f in sorted(outdir.glob('*__*.npz'))]
    ctrls = [c for c in SUITE_CTRLS + demo.NAMES if any(r['ctrl'] == c for r in runs)]
    ctrls = list(dict.fromkeys(ctrls))
    names = list(cases())
    names = [n for n in names if any(r['case'] == n for r in runs)]
    lines = []
    for group, sel in (('all cases', lambda r: True), ('steps', lambda r: r['kind'] == 'step'),
                       ('ramps', lambda r: r['kind'] == 'ramp'), ('drags', lambda r: r['kind'] == 'drag')):
        lines.append(f'\n== {group}: median [worst] over cases')
        lines.append(f'{"":10s} {"n":>3s} {"div":>4s} {"final mm":>14s} {"settle s":>14s} {"late max mm":>16s} '
                     f'{"cases w/ bursts":>16s} {"bursts":>11s} {"speed mm/s":>14s} {"full pull":>9s}')
        for c in ctrls:
            rs = [r for r in runs if r['ctrl'] == c and sel(r)]
            if not rs:
                continue
            ok = [r for r in rs if not r['div']]
            div = len(rs) - len(ok)

            def mw(k, worst=max):
                v = np.array([r[k] for r in ok], float)
                if not len(v):
                    return '-'
                nn = np.isnan(v)
                w = 'never' if nn.any() else f'{worst(v):.1f}'
                return f'{np.nanmedian(v):.1f} [{w}]' if (~nn).any() else 'never'
            nb = sum(r['bursts'] > 0 for r in ok)
            bt = np.array([r['bursts'] for r in ok]) if ok else np.zeros(1)
            lines.append(f'{c:10s} {len(rs):3d} {div:4d} {mw("final"):>14s} {mw("settle"):>14s} {mw("late"):>16s} '
                         f'{nb:>9d} of {len(ok):<3d}  {np.median(bt):4.0f} [{bt.max():3d}] {mw("speed"):>14s} '
                         f'{np.mean([r["fullpull"] for r in rs]):9.2f}')
    txt = '\n'.join(lines)
    print(txt)
    (outdir / 'summary.txt').write_text(txt + '\n')
    # error grid: one panel per case, one line per controller
    cols = 6
    rows = -(-len(names) // cols)
    fig, axs = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.2 * rows), squeeze=False)
    colors = dict(zip(demo.NAMES, ('tab:blue', 'tab:olive', 'tab:gray', 'tab:purple', 'tab:red')))
    for i, n in enumerate(names):
        ax = axs[i // cols, i % cols]
        for c in ctrls:
            f = outdir / f'{n}__{c}.npz'
            if not f.exists():
                continue
            z = np.load(f)
            t = np.arange(len(z['e'])) * 0.01
            ax.semilogy(t, np.maximum(z['e'], 0.3), lw=0.8, color=colors.get(c), label=c)
            ax.axvline(float(z['stop_s']), color='k', lw=0.5, ls=':')
        dist = next(r['dist_mm'] for r in runs if r['case'] == n)
        ax.set_title(f'{n}  ({dist:.0f} mm)', fontsize=9)
        ax.set_ylim(0.3, 600)
        ax.tick_params(labelsize=7)
    for j in range(len(names), rows * cols):
        axs[j // cols, j % cols].axis('off')
    axs[0, 0].legend(fontsize=7)
    fig.supylabel('tip-target error (mm, log)')
    fig.supxlabel('t (s); dotted: target stops')
    plt.tight_layout()
    plt.savefig(outdir / 'grid.png', dpi=70)
    print(f'-> {outdir / "summary.txt"}, {outdir / "grid.png"}')


# ---- live view -------------------------------------------------------------------------------------------------------
def view(name, ctrl):
    import mujoco.viewer
    c = cases()[name]
    hx = demo.Helix(ROBOT)
    print(f'settling ({ROBOT["settle"]:g} s sim) ...', flush=True)
    hx.settle()
    path, stop = case_schedule(c, hx.dt, hx.start_tip)
    print(f'case {name} ({c["kind"]}, {c["dist_mm"]:.0f} mm), controller {ctrl}; the target stops at '
          f'{stop * hx.dt:.1f} s. Space pauses; close the window to quit.', flush=True)
    frame = 1.0 / 60.0
    k = 0
    with mujoco.viewer.launch_passive(hx.m, hx.d) as v:
        while v.is_running() and k < len(path):
            t_frame = time.time()
            with v.lock():
                for _ in range(round(frame / hx.dt)):
                    if k >= len(path):
                        break
                    hx.d.mocap_pos[hx.mocap] = path[k]
                    hx.step(ctrl)
                    k += 1
            v.sync()
            if k % 500 < round(frame / hx.dt):
                print(f't {hx.d.time:5.1f} s  error {1e3 * np.linalg.norm(hx.target() - hx.tip()):6.1f} mm', flush=True)
            time.sleep(max(0.0, frame - (time.time() - t_frame)))
        print('case finished; close the window to quit.', flush=True)
        while v.is_running():
            time.sleep(0.1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--make-targets', action='store_true')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--run', metavar='OUTDIR')
    ap.add_argument('--summary', metavar='OUTDIR')
    ap.add_argument('--view', metavar='CASE')
    ap.add_argument('--controller', default='id-clf-qp', choices=demo.NAMES)
    ap.add_argument('--controllers', nargs='+', default=list(SUITE_CTRLS), choices=demo.NAMES)
    ap.add_argument('--cases', nargs='+')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if a.make_targets:
        make_targets()
    elif a.list:
        for n, c in cases().items():
            print(f'{n:14s} {c["kind"]:5s} {c["dist_mm"]:6.0f} mm')
    elif a.run:
        Path(a.run).mkdir(parents=True, exist_ok=True)
        jobs = [(n, c, a.run) for n in (a.cases or list(cases())) for c in a.controllers]
        jobs.sort(key=lambda j: j[1] == 'id-clf-qp', reverse=True)   # slowest controller first
        from multiprocessing import Pool
        with Pool(a.workers) as p:
            list(p.imap_unordered(run_one, jobs))
        summary(a.run)
    elif a.summary:
        summary(a.summary)
    elif a.view:
        view(a.view, a.controller)
    else:
        ap.print_help()
