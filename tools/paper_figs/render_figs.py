#!/usr/bin/env python3
"""Paper Figs. 1 and 2: offscreen renders of the MyoHand, the Helix (helix9) and SpiRob on a white background.

  fig_robots.pdf/png    Fig. 1: the three robots, each at the end of ours' P2 hold
  fig_configs.pdf/png   Fig. 2: (i) set-point regulation, each robot at the end of the P1..P4 holds of ours' sequence
                        run (target red, tracked point green, the set-point loop dotted); (ii) SpiRob tracking a held-out
                        planned trajectory (poses every 2 s, faded, with the planned tip path)

Poses come from fresh runs of ours: tools/sequence_demo_robots.py's loop for helix9 and the MyoHand, utils.simulate_model
for SpiRob's sequence (as run_all.py), planning/track_plan.py's trial for the tracking panel.

Usage (repo root, needs EGL: queue it on the gpu group):
  MUJOCO_GL=egl uv run python -u tools/paper_figs/render_figs.py [--sheet] [--out tools/hardware_figs/figures]
--sheet renders a camera contact sheet per robot instead (for choosing views).
"""
import argparse
import contextlib
import io
import os
import sys
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
from sequence_targets import SEQUENCE_HOLD_SECONDS, SEQUENCE_TARGETS  # noqa: E402

W, H = 900, 900
RED = np.array([0.85, 0.15, 0.12, 1.0], np.float32)
GREEN = np.array([0.10, 0.70, 0.25, 1.0], np.float32)
PATH = np.array([0.25, 0.25, 0.25, 0.9], np.float32)
# camera per robot: lookat, distance, azimuth, elevation
CAMS = {
    'myohand': dict(lookat=[-0.17, -0.50, 1.43], distance=0.42, azimuth=-40, elevation=-35),
    # five-fingertip hand: centred on its four set-point postures' tips (lower than the index-tip loop above)
    'myohand5': dict(lookat=[-0.17, -0.54, 1.38], distance=0.44, azimuth=-55, elevation=-30),
    # hangs from z 0.70 to 0.26; the set-point loop's plane has normal ~(-0.6, 0, 0.8). Seen from below (face-on at
    # az 180, el +53) so the body does not hide the tip and the target.
    'helix9': dict(lookat=[0.0, 0.0, 0.45], distance=1.0, azimuth=180, elevation=35),
    'spirob_horz': dict(lookat=[0.0, 0.17, 0.12], distance=0.62, azimuth=165, elevation=-5),
}
# Fig. 1 views where they differ from CAMS: the helix from above, showing its mount and segment stack
FIG1_CAMS = {'helix9': dict(lookat=[0.0, 0.0, 0.45], distance=1.0, azimuth=0, elevation=-40)}
# The paper's MyoHand is the five-fingertip hand (myohand5, 2026-12-23).
LABELS = {'myohand5': 'MyoHand', 'helix9': 'Helix', 'spirob_horz': 'SpiRob'}
DEMO = ('myohand5', 'helix9')     # robots posed by tools/sequence_demo_robots.py's loop
ROBOTS = list(LABELS)


# ---------------------------------------------------------------------------------------------------------------- poses
def demo_poses(robot):
    import sequence_demo_robots as sdr
    with contextlib.redirect_stdout(io.StringIO()):
        sdr.simulate(robot, 'id_clf_qp', qpos_every=0.05)
    hx = sdr.simulate.hx
    site = hx.site
    return hx.m, sdr.simulate.qpos, site


def spirob_sequence_poses():
    import utils
    from robot import SPIROB_TRACKED_SITE
    with contextlib.redirect_stdout(io.StringIO()):
        logs = utils.simulate_model(headless=True, control_scheme='id_clf_qp', experiment='sequence',
                                    model_name='spirob_horz', log_qpos=True)
        from robot import Robot
        r = Robot('spirob_horz', 'id_clf_qp')
        r.initialize_simulation_state()
    t, q = np.asarray(logs['qpos_time']), np.asarray(logs['qpos'])
    t = t - t[0]
    idx = np.searchsorted(t, np.arange(0, t[-1], 0.05))
    return r.model, [(t[i], q[i]) for i in idx], r.model.site(SPIROB_TRACKED_SITE).id


def spirob_tracking(plan_name='fig8_h'):
    from planning import track_plan
    plan = ROOT / 'results' / 'planning' / 'plans' / 'heldout' / 'mjtrajopt' / f'{plan_name}.npz'
    out = Path(os.environ.get('RUN_DIR', '/tmp')) / 'track'
    out.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        track_plan.trial(('ID-CLF-QP', 'track', str(plan), str(out), True, True))
    tr = np.load(out / 'trace_track_ID-CLF-QP.npz')
    P = np.load(plan)
    return tr['qpos'], tr['qpos_t'], P['x_plan'], P['t']


# --------------------------------------------------------------------------------------------------------------- render
class Scene:
    def __init__(self, model, robot, cam=None):
        self.m = model
        self.m.vis.global_.offwidth = max(W, self.m.vis.global_.offwidth)
        self.m.vis.global_.offheight = max(H, self.m.vis.global_.offheight)
        self.d = mujoco.MjData(model)
        for g in range(model.ngeom):     # hide floors and the mocap target (drawn here instead)
            b = model.geom_bodyid[g]
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE or model.body_mocapid[b] >= 0:
                model.geom_rgba[g, 3] = 0.0
        if robot in ('myohand', 'myohand5'):   # 39 muscle paths: thin and faded so the hand stays readable
            model.tendon_width[:] = 0.3 * model.tendon_width
            model.tendon_rgba[:, 3] = 0.35
        self.r = mujoco.Renderer(model, H, W)
        self.cam = mujoco.MjvCamera()
        c = cam or CAMS[robot]
        self.cam.lookat[:] = c['lookat']
        self.cam.distance, self.cam.azimuth, self.cam.elevation = c['distance'], c['azimuth'], c['elevation']
        self.opt = mujoco.MjvOption()
        self.opt.sitegroup[:] = 0

    def _sphere(self, scn, pos, size, rgba):
        if scn.ngeom >= scn.maxgeom:
            return
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]),
                            np.asarray(pos, float), np.eye(3).ravel(), np.asarray(rgba, np.float32))
        scn.ngeom += 1

    def _line(self, scn, a, b, width, rgba):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                            np.asarray(rgba, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(a, float), np.asarray(b, float))
        scn.ngeom += 1

    def image(self, qpos, extras=(), ghosts=(), alpha_robot=1.0):
        """RGBA image of the robot at qpos; extras: list of ('sphere', pos, size, rgba) / ('line', a, b, w, rgba);
        ghosts: earlier qpos drawn faded (alpha-blended renders of the robot alone)."""
        layers = [(q, 0.22) for q in ghosts] + [(qpos, alpha_robot)]
        out = np.ones((H, W, 3))
        alpha_acc = np.zeros((H, W))
        for i, (q, a) in enumerate(layers):
            last = i == len(layers) - 1
            rgb, mask = self._render(q, extras if last else ())
            out = out * (1 - a * mask[..., None]) + a * mask[..., None] * rgb
            alpha_acc = np.maximum(alpha_acc, a * mask)
        return np.dstack([out, np.ones((H, W))])

    def _render(self, q, extras):
        self.d.qpos[:] = q
        mujoco.mj_forward(self.m, self.d)
        self.r.update_scene(self.d, self.cam, self.opt)
        scn = self.r.scene
        scn.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
        for e in extras:
            if e[0] == 'sphere':
                self._sphere(scn, *e[1:])
            else:
                self._line(scn, *e[1:])
        rgb = self.r.render().astype(float) / 255.0
        self.r.enable_depth_rendering()
        depth = self.r.render()
        self.r.disable_depth_rendering()
        far = depth.max()
        mask = (depth < far * 0.999).astype(float)
        return rgb, mask


def crop(images, pad=20):
    """Common crop of a list of RGBA images to the union of their non-white area."""
    nonwhite = np.zeros(images[0].shape[:2], bool)
    for im in images:
        nonwhite |= np.any(im[..., :3] < 0.97, axis=2)
    ys, xs = np.nonzero(nonwhite)
    if not len(ys):
        return images
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, images[0].shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, images[0].shape[1])
    return [im[y0:y1, x0:x1] for im in images]


def loop_lines(pts, n=60):
    """Dotted closed curve through the four set points (a smooth periodic interpolation)."""
    P = np.asarray(pts[:4], float)
    c = P.mean(axis=0)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    # ellipse through the four points: P1 at 0, P2 at pi/2, ...
    a, b = (P[0] - P[2]) / 2, (P[1] - P[3]) / 2
    curve = c + np.outer(np.cos(th), a) + np.outer(np.sin(th), b)
    return [('sphere', p, 0.0025 if np.linalg.norm(a) > 0.03 else 0.0015, PATH) for p in curve[::2]]


def snapshots(model, poses, site, robot):
    sc = Scene(model, robot)
    T = SEQUENCE_HOLD_SECONDS
    tg = SEQUENCE_TARGETS[robot]
    times = [T * (k + 1) - 0.05 for k in range(4)]
    ims = []
    for k, tt in enumerate(times):
        q = min(poses, key=lambda p: abs(p[0] - tt))[1]
        sc.d.qpos[:] = q
        mujoco.mj_forward(sc.m, sc.d)
        tips = sc.d.site_xpos[site].reshape(-1, 3)           # myohand5: the five fingertips
        goals = np.reshape(tg[k], (-1, 3))
        size = 0.006 if robot.startswith('myohand') else 0.012
        # a dotted loop through the set points for single-point robots; myohand5's set points are whole-hand postures
        ex = (loop_lines(tg) if np.ndim(tg) == 2 else []) + [('sphere', g, size, RED) for g in goals] \
            + [('sphere', p, size * 0.6, GREEN) for p in tips]
        ims.append(sc.image(q, ex))
    return ims, sc


def sheet(robot, model, q, site, out):
    """Camera contact sheet for one robot pose."""
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    base = dict(CAMS[robot])
    for i, ax in enumerate(axes.ravel()):
        az = base['azimuth'] + 30 * (i % 4 - 1.5)
        el = base['elevation'] + [-20, 0, 15][i // 4]
        CAMS[robot] = dict(base, azimuth=az, elevation=el)
        sc = Scene(model, robot)
        ax.imshow(sc.image(q)[..., :3])
        ax.set_title(f'az {az:.0f} el {el:.0f}')
        ax.axis('off')
    CAMS[robot] = base
    fig.savefig(out / f'sheet_{robot}.png', dpi=60)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'tools' / 'hardware_figs' / 'figures'))
    ap.add_argument('--sheet', action='store_true')
    ap.add_argument('--plan', default='fig8_h')
    ap.add_argument('--cache', help='pickle of the simulated poses: written if missing, else reused (camera tweaks)')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import pickle
    cache = Path(a.cache) if a.cache else None
    if cache and cache.exists():
        poses, track_data = pickle.loads(cache.read_bytes())
        import sequence_demo_robots as sdr
        from robot import Robot
        data = {}
        with contextlib.redirect_stdout(io.StringIO()):
            for robot in DEMO:
                hx = sdr.make(robot)[0]
                data[robot] = (hx.m, poses[robot][0], hx.site)
            r = Robot('spirob_horz', 'id_clf_qp')
        data['spirob_horz'] = (r.model, poses['spirob_horz'][0], poses['spirob_horz'][1])
        print('poses from cache', flush=True)
    else:
        data = {}
        for robot in DEMO:
            data[robot] = demo_poses(robot)
            print(f'{robot}: {len(data[robot][1])} poses', flush=True)
        data['spirob_horz'] = spirob_sequence_poses()
        print('spirob: sequence poses', flush=True)
        track_data = spirob_tracking(a.plan)
        if cache:
            cache.write_bytes(pickle.dumps(({k: (v[1], v[2]) for k, v in data.items()}, track_data)))

    if a.sheet:
        for robot in ROBOTS:
            m, poses, site = data[robot]
            q = min(poses, key=lambda p: abs(p[0] - 2 * SEQUENCE_HOLD_SECONDS + 0.05))[1]
            sheet(robot, m, q, site, out)
        print('sheets written', flush=True)
        return

    # Fig. 1: each robot at the end of the P2 hold
    fig1 = []
    for robot in ROBOTS:
        m, poses, site = data[robot]
        q = min(poses, key=lambda p: abs(p[0] - 2 * SEQUENCE_HOLD_SECONDS + 0.05))[1]
        fig1.append(crop([Scene(m, robot, FIG1_CAMS.get(robot)).image(q)])[0])
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), gridspec_kw=dict(wspace=0.05))
    for ax, im, robot, tag in zip(axes, fig1, ROBOTS, 'abc'):
        ax.imshow(im[..., :3])
        ax.set_xlabel(f'({tag}) {LABELS[robot]}', fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.savefig(out / 'fig_robots.pdf', bbox_inches='tight')
    fig.savefig(out / 'fig_robots.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('wrote fig_robots', flush=True)

    # Fig. 2
    rows = {}
    for robot in ROBOTS:
        m, poses, site = data[robot]
        ims, _ = snapshots(m, poses, site, robot)
        rows[robot] = crop(ims)
    qtr, qt, xplan, tplan = track_data
    m, _, site = data['spirob_horz']
    sc = Scene(m, 'spirob_horz')
    pick = [np.argmin(np.abs(qt - s)) for s in np.arange(2.0, qt[-1], 4.0)]
    path = [('line', xplan[i], xplan[i + 10], 0.0012, PATH) for i in range(0, len(xplan) - 10, 10)]
    track = crop([sc.image(qtr[pick[-1]], path, ghosts=[qtr[i] for i in pick[:-1]])])[0]

    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, 1, 1.3], wspace=0.04, hspace=0.08)
    for r_i, robot in enumerate(ROBOTS):
        for k in range(4):
            ax = fig.add_subplot(gs[r_i, k])
            ax.imshow(rows[robot][k][..., :3])
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r_i == 0:
                ax.set_title(f'P{k + 1}', fontsize=8)
            if r_i == len(ROBOTS) - 1:
                ax.set_xlabel(f't = {int(SEQUENCE_HOLD_SECONDS * (k + 1))} s', fontsize=8)
            if k == 0:
                ax.set_ylabel(LABELS[robot], fontsize=9)
    ax = fig.add_subplot(gs[2, 4])
    ax.imshow(track[..., :3])
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel('tracking a planned path', fontsize=8)
    fig.text(0.40, 0.92, '(i) Set-point regulation', ha='center', fontsize=9)
    fig.text(0.84, 0.92, '(ii) Trajectory tracking', ha='center', fontsize=9)
    fig.savefig(out / 'fig_configs.pdf', bbox_inches='tight')
    fig.savefig(out / 'fig_configs.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('wrote fig_configs', flush=True)


if __name__ == '__main__':
    main()
