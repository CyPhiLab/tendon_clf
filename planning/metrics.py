"""Tracking metrics for the planning benchmark."""
import numpy as np

WARMUP = 1.0   # s excluded from the tip-acceleration RMS


def tip_dist(a, b):
    """Tip error per row: |a - b| for one tracked point; for several (stacked 3-D tips, 15 columns on myohand5) the mean
    over the tips of each tip's distance."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return np.linalg.norm(d.reshape(d.shape[:-1] + (-1, 3)), axis=-1).mean(axis=-1)


def holds(t, xd, min_len=0.3):
    """Windows (t0, t1, point) where the desired path stays still for at least min_len s (the first is skipped)."""
    still = np.r_[True, np.abs(np.diff(xd, axis=0)).max(axis=1) < 1e-9]
    out, i = [], 0
    while i < len(t):
        if still[i]:
            j = i
            while j < len(t) and still[j]:
                j += 1
            if t[j - 1] - t[i] >= min_len and i > 0:
                out.append((t[i], t[j - 1], xd[i]))
            i = j
        else:
            i += 1
    return out


def acc_rms(t, x):
    """RMS tip acceleration (m/s^2) after WARMUP, from a lightly smoothed tip path: a smoothness measure. Several tips:
    the RMS over tips and time."""
    k = 5
    xs = np.vstack([np.convolve(x[:, j], np.ones(k) / k, mode='same') for j in range(x.shape[1])]).T
    a = np.gradient(np.gradient(xs, t, axis=0), t, axis=0)
    w = (t > WARMUP) & (t < t[-1] - 0.1)
    a = a[w].reshape(w.sum(), -1, 3)
    return float(np.sqrt((np.linalg.norm(a, axis=2) ** 2).mean()))


def score(t, x, ref_t, ref_x, desired_t=None, desired_x=None):
    """Metrics of a tip path x(t) against a reference path (the plan) and, optionally, the desired path.

    plan_*: distance from the reference (linear interpolation); desired_*: distance from the desired path
    (zero-order hold, as planners and controllers see it); holds: final error (mean over the last 0.3 s) at each
    window where the desired path is still, and how many end within 2 mm."""
    xr = np.array([np.interp(t, ref_t, ref_x[:, j]) for j in range(ref_x.shape[1])]).T
    e = tip_dist(x, xr)
    out = dict(plan_mean=float(e.mean()), plan_p95=float(np.percentile(e, 95)), plan_max=float(e.max()),
               acc_rms=acc_rms(t, x))
    if desired_t is not None:
        i = np.clip(np.searchsorted(desired_t, t, side='right') - 1, 0, len(desired_t) - 1)
        ed = tip_dist(x, desired_x[i])
        finals = []
        for a, b, p in holds(desired_t, desired_x):
            w = (t >= a) & (t <= b)
            if w.sum() >= 5:
                tt, ee = t[w] - a, tip_dist(x[w], p)
                finals.append(float(ee[tt >= tt[-1] - 0.3].mean()))
        out.update(desired_mean=float(ed.mean()), desired_p95=float(np.percentile(ed, 95)), desired_max=float(ed.max()),
                   hold_final=finals, holds_within_2mm=int(sum(f < 0.002 for f in finals)))
    return out
