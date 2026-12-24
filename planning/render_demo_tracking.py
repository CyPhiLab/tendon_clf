"""Render controllers tracking one reference on a demo robot (helix9, myohand), side by side, plus diagnostics.

Each column is one controller variant (track_plan.py names, e.g. "IC-QP Kp4 Kd2"), run through the same demo loop and
scoring as the benchmark (track_plan.demo_trial). Two views per column: side (top row) and from above (bottom row).
Grey dots: the reference path; red sphere: the current reference point. Label: time, tip error, total activation.

Also writes diag.png (per variant: tip error, sum of activations, excitation switching per second, and how far each
joint group moves from the start) and diag.json with the same numbers. Muscle robots only for the activation panels.

Usage (repo root, queued, MUJOCO_GL=egl):
  uv run python -u planning/render_demo_tracking.py PLAN.npz "IC-QP Kp4 Kd2" "IC-QP" "ID-CLF-QP" [--out DIR]
"""
import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from planning import track_plan  # noqa: E402
from planning.metrics import tip_dist  # noqa: E402

W, H, FPS = 480, 360, 30
FONT = ImageFont.load_default(size=15)


def record(variant, plan, robot):
    """Run one variant; return (result dict, states sampled at FPS, per-step diagnostics)."""
    states, diag = [], dict(t=[], err=[], act=[], ctrl=[], qpos=[])
    holder = {}

    def on_step(hx, k, xd):
        d = hx.d
        holder['hx'] = hx
        every = round(1.0 / (FPS * hx.dt))
        if k % every == 0:
            states.append((d.time, d.qpos.copy(), d.act.copy(), xd.copy()))
        if k % max(1, round(0.01 / hx.dt)) == 0:     # diagnostics at 100 Hz
            diag['t'].append(d.time)
            diag['err'].append(float(tip_dist(d.site_xpos[hx.site].ravel(), xd)))   # mean over tips on myohand5
            diag['act'].append(d.act.copy() if hx.m.na else np.zeros(0))
            diag['ctrl'].append(d.ctrl.copy())
            diag['qpos'].append(d.qpos.copy())

    with contextlib.redirect_stdout(io.StringIO()):
        res = track_plan.demo_trial(variant, 'track', str(plan), '.', False, robot, {}, None, on_step=on_step)
    return res, states, {k: np.array(v) for k, v in diag.items()}, holder['hx']


def joint_groups(m):
    """Joint index groups by name: forearm/wrist, thumb, index, other fingers."""
    g = {'forearm+wrist': [], 'thumb': [], 'index': [], 'other fingers': [], 'all (helix9)': []}
    for j in range(m.njnt):
        n = m.joint(j).name.lower()
        if n in ('pro_sup', 'deviation', 'flexion'):
            g['forearm+wrist'].append(j)
        elif n.startswith(('cmc_', 'mp_', 'ip_')):
            g['thumb'].append(j)
        elif n[:3] in ('mcp', 'pm2', 'md2') and '2' in n:
            g['index'].append(j)
        elif n[:3] in ('mcp', 'pm3', 'pm4', 'pm5', 'md3', 'md4', 'md5'):
            g['other fingers'].append(j)
        elif m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            g['all (helix9)'].append(j)
    return {k: v for k, v in g.items() if v}


def label(img, lines, color=(255, 255, 255)):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    for i, s in enumerate(lines):
        dr.text((8, 6 + 19 * i), s, font=FONT, fill=color, stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(im)


def add_path(scn, pts, rgba=(0.6, 0.6, 0.6, 0.6), size=0.0015):
    for p in pts:
        if scn.ngeom >= scn.maxgeom:
            return
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]), p,
                            np.eye(3).flatten(), np.array(rgba, np.float32))
        scn.ngeom += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('plan')
    ap.add_argument('variants', nargs='+')
    ap.add_argument('--out', default=os.environ.get('RUN_DIR', '.'))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    P = np.load(a.plan)
    robot = str(P['robot'])
    runs = {}
    for v in a.variants:
        res, states, diag, hx = record(v, a.plan, robot)
        runs[v] = (res, states, diag)
        print(f'{v}: mean {1e3 * res["plan_mean"]:.1f} mm, p95 {1e3 * res["plan_p95"]:.1f}, max {1e3 * res["plan_max"]:.1f}, '
              f'qp failures {res["qp_failures"]} {res["stop"]}', flush=True)
    m = hx.m
    d = mujoco.MjData(m)
    xs = P['x_plan'].reshape(-1, 3)          # all tips' points (myohand5: five per row)
    lo, hi = xs.min(0), xs.max(0)
    centre, span = 0.5 * (lo + hi), float(np.max(hi - lo))
    cams = []
    if robot == 'helix9':   # hangs from its base (z ~0.68) down to the tip: side view of the whole body, then from below
        mujoco.mj_forward(m, d)
        allp = np.vstack([d.xpos[1:], xs])
        c_all, span_all = 0.5 * (allp.min(0) + allp.max(0)), float(np.max(allp.max(0) - allp.min(0)))
        views = [(c_all, 1.5 * span_all, 0.0, -10.0, 'side view'), (centre, max(0.3, 2.2 * span), 0.0, 89.0, 'view from below')]
    else:
        views = [(centre, max(0.3, 2.2 * span), 0.0, -10.0, 'side view'), (centre, max(0.3, 2.2 * span), 0.0, -89.0, 'top view')]
    for look, dist, az, elev, _ in views:
        c = mujoco.MjvCamera()
        c.lookat[:] = look
        c.distance = dist
        c.azimuth, c.elevation = az, elev
        cams.append(c)
    rnd = mujoco.Renderer(m, H, W)
    rnd._scene.maxgeom = max(rnd._scene.maxgeom, 3000)
    path_pts = P['x_plan'][::5].reshape(-1, 3) if P['x_plan'].shape[1] > 3 else xs[::5]
    if len(path_pts) > 2500:
        path_pts = path_pts[::len(path_pts) // 2500 + 1]
    nfr = min(len(s) for _, s, _ in runs.values())
    name = Path(a.plan).stem
    video = out / f'{robot}_{name}.mp4'
    ff = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', f'{len(runs) * W}x{2 * H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264',
                           '-pix_fmt', 'yuv420p', '-crf', '23', str(video)], stdin=subprocess.PIPE)
    mid = None
    for f in range(nfr):
        cols = []
        for v, (res, states, diag) in runs.items():
            t, q, act, xd = states[f]
            d.qpos[:] = q
            if m.na:
                d.act[:] = act
            d.mocap_pos[hx.mocap] = xd.reshape(d.mocap_pos[hx.mocap].shape)
            mujoco.mj_forward(m, d)
            e = 1e3 * tip_dist(d.site_xpos[hx.site].ravel(), xd)
            tiles = []
            for j, cam in enumerate(cams):
                rnd.update_scene(d, cam)
                add_path(rnd._scene, path_pts)
                img = rnd.render()
                lines = ([v, f't {t:5.2f} s  {"mean-tip " if m.nmocap > 1 else ""}error {e:5.1f} mm'] + ([f'sum activation {act.sum():5.2f}'] if m.na else [])
                         if j == 0 else [views[j][4]])
                tiles.append(label(img, lines))
            cols.append(np.concatenate(tiles, axis=0))
        frame = np.concatenate(cols, axis=1)
        if f == nfr // 2:
            mid = frame
        ff.stdin.write(frame.tobytes())
    ff.stdin.close()
    ff.wait()
    rnd.close()
    Image.fromarray(mid).save(out / f'{robot}_{name}_mid.png')

    # diagnostics
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups = joint_groups(m)
    q0 = P['qpos'][0]
    summary = {}
    fig, ax = plt.subplots(4, 1, figsize=(10, 11))
    for a_ in ax[1:3]:
        a_.sharex(ax[0])
    ax[2].set_xlabel('time (s)')
    for v, (res, states, diag) in runs.items():
        t = diag['t']
        ax[0].plot(t, 1e3 * diag['err'], lw=1, label=v)
        s = dict(plan_mean_mm=1e3 * res['plan_mean'], plan_max_mm=1e3 * res['plan_max'], acc_rms=res['acc_rms'])
        if True:   # muscles: activation and excitation; helix9: cable tension (ctrl) for both
            C = diag['ctrl']
            A = diag['act'] if m.na else C
            ax[1].plot(t, A.sum(1), lw=1, label=v)
            dt = np.diff(t).mean()
            sw = np.abs(np.diff(C, axis=0)).sum(1) / dt              # excitation change per second (sum over muscles)
            k = max(1, int(round(0.2 / dt)))
            ax[2].plot(t[1:], np.convolve(sw, np.ones(k) / k, 'same'), lw=1, label=v)
            lo_, hi_ = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
            sat = (C < lo_ + 1e-3 * (hi_ - lo_)) | (C > hi_ - 1e-3 * (hi_ - lo_))
            s.update(mean_sum_activation=float(A.sum(1).mean()), max_sum_activation=float(A.sum(1).max()),
                     excitation_change_per_s=float(sw.mean()), frac_excitation_saturated=float(np.mean(sat)))
        Q = diag['qpos']
        disp = {g: float(np.sqrt(np.mean((Q[:, m.jnt_qposadr[js]] - q0[m.jnt_qposadr[js]]) ** 2))) for g, js in groups.items()}
        s['joint_rms_from_start_rad'] = disp
        summary[v] = s
    xg = np.arange(len(groups))
    wbar = 0.8 / len(runs)
    for i, v in enumerate(runs):
        ax[3].bar(xg + i * wbar, [summary[v]['joint_rms_from_start_rad'][g] for g in groups], wbar, label=v)
    ax[3].set_xticks(xg + 0.4 - wbar / 2, list(groups))
    ax[0].set_ylabel('tip error (mm)')
    ax[1].set_ylabel('sum of activations' if m.na else 'sum of cable tensions (ctrl)')
    ax[2].set_ylabel(('excitation' if m.na else 'tension') + ' change\n(sum |du|/s, 0.2 s avg)')
    ax[3].set_ylabel('joint RMS from start (rad)')
    ax[0].legend(fontsize=8)
    ax[0].set_title(f'{robot} {name}')
    fig.tight_layout()
    fig.savefig(out / f'{robot}_{name}_diag.png', dpi=110)
    (out / f'{robot}_{name}_diag.json').write_text(json.dumps(summary, indent=1))
    for v, s in summary.items():
        print(v, json.dumps({k: (round(x, 3) if isinstance(x, float) else {g: round(y, 3) for g, y in x.items()})
                             for k, x in s.items()}), flush=True)
    print(f'wrote {video}')


if __name__ == '__main__':
    main()
