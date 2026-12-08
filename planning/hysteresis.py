"""Is the tension -> resting tip map unique on SpiRob? For each test input u*, approach it from several histories
(start at rest, hold a pre-condition input u_pre for PRE s, ramp linearly to u* over RAMP s, hold HOLD s) and
compare where the tip comes to rest. Histories: straight from rest, plus the 8 corners of the full input box.
Reports per u*: spread of the settled tips (max pairwise distance, and max distance from the from-rest result),
and flags runs still moving over the last second.
Usage (repo root): uv run python -u planning/hysteresis.py [--workers N]"""
import argparse, contextlib, io, itertools, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tools'))
ROBOT, PRE, RAMP, HOLD = 'spirob_horz', 4.0, 2.0, 8.0
LO, HI = -1.9, -0.1
TESTS = {
    'all 0.4': [-0.4] * 3, 'all 1.0': [-1.0] * 3, 'all 1.6': [-1.6] * 3,
    'mix A': [-0.4, -1.0, -1.6], 'mix B': [-1.6, -0.4, -1.0], 'mix C': [-1.0, -1.6, -0.4],
    'hold 21s': [-1.07, -0.99, -1.06], 'hold 27s': [-0.81, -0.77, -0.76], 'hold 60s': [-0.58, -0.55, -0.53],
    'near min': [-0.2, -0.25, -0.15],
}
HIST = {'rest': None, **{'corner ' + ''.join('H' if c == HI else 'P' for c in cs): list(cs)
                         for cs in itertools.product((HI, LO), repeat=3)}}   # P = full pull (-1.9), H = slack-ish (-0.1)

_sim = None
def trial(args):
    global _sim
    test, hist = args
    import warnings; warnings.filterwarnings('ignore'); os.chdir(ROOT)
    with contextlib.suppress(OSError): os.nice(10)
    import mujoco, sampled_setpoints as S
    if _sim is None:
        with contextlib.redirect_stdout(io.StringIO()): _sim = S.Sim(ROBOT)
    s = _sim; m, d, r = s.m, s.d, s.robot
    ustar = np.array(TESTS[test]); upre = ustar if HIST[hist] is None else np.array(HIST[hist])
    s._rest(s.q0, upre)
    dt = m.opt.timestep; xs = []
    total = PRE + RAMP + HOLD
    for i in range(round(total / dt)):
        t = i * dt
        a = 0.0 if t < PRE else min(1.0, (t - PRE) / RAMP)
        r.apply_control_input((1 - a) * upre + a * ustar)
        mujoco.mj_step(m, d)
        if t >= total - 1.0: xs.append(s.tracked())
    xs = np.array(xs)
    if not np.all(np.isfinite(xs)): return test, hist, None, np.inf, 0
    return test, hist, xs[-1], float(np.linalg.norm(xs - xs[-1], axis=1).max()), int(d.ncon)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=4); a = ap.parse_args()
    t0 = time.time(); jobs = [(t, h) for t in TESTS for h in HIST]
    with ProcessPoolExecutor(a.workers) as ex: res = list(ex.map(trial, jobs))
    R = {(t, h): (x, mv, nc) for t, h, x, mv, nc in res}
    out = Path(os.environ.get('RUN_DIR', '/tmp')) / 'hysteresis.npz'
    np.savez(out, tests=list(TESTS), hists=list(HIST), x=np.array([[R[(t, h)][0] if R[(t, h)][0] is not None else [np.nan]*3 for h in HIST] for t in TESTS]),
             moving=np.array([[R[(t, h)][1] for h in HIST] for t in TESTS]))
    print(f'{len(jobs)} runs in {time.time()-t0:.0f} s; pre {PRE}s, ramp {RAMP}s, hold {HOLD}s\n')
    print('per test input: settled tip from rest; max distance from that across histories (mm) and which history;'
          ' max pairwise spread (mm); runs still moving > 1 mm in the last 1 s')
    for t in TESTS:
        X = np.array([R[(t, h)][0] for h in HIST]); x0 = X[0]
        dist = np.linalg.norm(X - x0, axis=1); k = int(np.nanargmax(dist))
        pair = max(np.linalg.norm(p - q) for p, q in itertools.combinations(X, 2))
        mv = [h for h in HIST if R[(t, h)][1] > 1e-3]
        print(f'{t:9s} u*={np.round(TESTS[t], 2)}  rest-> {np.round(x0, 3)}  max dev {1e3*dist[k]:5.1f} ({list(HIST)[k]})'
              f'  spread {1e3*pair:5.1f}  contacts(rest) {R[(t, "rest")][2]:2d}  moving: {mv or "-"}')
        print('           per history dev mm: ' + ' '.join(f'{h.replace("corner ", "")}:{1e3*dd:4.1f}' for h, dd in zip(HIST, dist)))
