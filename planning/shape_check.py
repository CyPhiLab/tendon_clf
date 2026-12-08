"""Shape drift: how far a tracking run's joint configuration is from the plan's over time, next to the tip error, and
whether shape leads tip (cross-correlation lag). This is how the wp1 snap-through failure was found (planning/README.md).
Inputs: a plan.npz and traces from planning/track_plan.py --log-qpos (trace_track_<variant>.npz), or other plan.npz files.
Usage: uv run python planning/shape_check.py PLAN.npz TRACE.npz [TRACE2.npz ...]"""
import sys, numpy as np
P = np.load(sys.argv[1]); pt, pq, px = P['t'], P['qpos'], P['x_plan']
for f in sys.argv[2:]:
    R = np.load(f)
    if 'qpos_t' in R: rt, rq = R['qpos_t'], R['qpos']; xt, xx = R['t'], R['x']
    else: rt, rq = R['t'], R['qpos']; xt, xx = R['t'], R['x_plan']
    n = min(len(pt), np.searchsorted(pt, rt[-1]))
    tt = pt[:n]
    q = np.array([np.interp(tt, rt, rq[:, j]) for j in range(rq.shape[1])]).T
    x = np.array([np.interp(tt, xt, xx[:, j]) for j in range(3)]).T
    dq = q - pq[:n]
    nj = dq.shape[1]
    shape_rms = np.sqrt((dq ** 2).mean(1))                       # rad, all joints
    prox, dist = np.sqrt((dq[:, :nj // 2] ** 2).mean(1)), np.sqrt((dq[:, nj // 2:] ** 2).mean(1))
    e_tip = np.linalg.norm(x - px[:n], axis=1)
    print(f'\n== {f.split("/")[-2]}/{f.split("/")[-1]}: shape vs plan (joint RMS deg) and tip error (mm)')
    print(' t(s)   shape  proximal  distal   tip')
    for k in range(0, n, 50):   # every 1 s at 0.02 s
        print(f'{tt[k]:5.1f}  {np.degrees(shape_rms[k]):6.2f}  {np.degrees(prox[k]):7.2f}  {np.degrees(dist[k]):6.2f}  {1e3*e_tip[k]:6.1f}')
    # lead/lag: lag (s) maximising the correlation of shape(t) with tip(t + lag)
    a = (shape_rms - shape_rms.mean()) / (shape_rms.std() + 1e-12); b = (e_tip - e_tip.mean()) / (e_tip.std() + 1e-12)
    lags = np.arange(-100, 101)
    c = [np.mean(a[max(0, -L):n - max(0, L)] * b[max(0, L):n - max(0, -L)]) for L in lags]
    L = lags[int(np.argmax(c))]
    print(f'mean shape diff {np.degrees(shape_rms.mean()):.2f} deg (proximal {np.degrees(prox.mean()):.2f}, distal {np.degrees(dist.mean()):.2f}); '
          f'corr(shape, tip) {np.corrcoef(shape_rms, e_tip)[0,1]:+.2f}; best lag: shape leads tip by {L*0.02:+.2f} s (corr {max(c):+.2f})')
