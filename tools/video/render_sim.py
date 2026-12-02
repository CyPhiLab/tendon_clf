"""Simulation segments: MuJoCo renders of the cached sequence runs, ours large and the baselines in a grid."""

import contextlib
import io
import sys
from pathlib import Path

import mujoco
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

import style
from sim_runs import CONTROLLERS, ROBOTS, hold_status, load_run
from style import ACCENT, BG, FG, FPS, H, MUTED, PANEL, W

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sequence_targets import SEQUENCE_HOLD_SECONDS, SEQUENCE_TARGETS  # noqa: E402

TRACKED_RGBA = (0.1, 0.95, 0.3, 1.0)
TARGET_RGBA = (0.95, 0.15, 0.15, 0.85)
GOOD, BAD = '#2cc18b', '#e5484d'
GRID_LINE = '#3a3f49'
VIEWS = {'tendon': (90.0, -10.0), 'helix': (100.0, -15.0), 'spirob_horz': (160.0, -15.0)}   # azimuth, elevation


def _rgb(hex_):
    return tuple(int(hex_[i:i + 2], 16) for i in (1, 3, 5))


def font(size, bold=False):
    prop = font_manager.FontProperties(family=style.RC['font.serif'], weight='bold' if bold else 'normal')
    return ImageFont.truetype(font_manager.findfont(prop), size)


class Scene:
    """One robot model set up for offscreen renders of logged states, framed on the given run."""

    def __init__(self, robot_name, width, height, frame_run=None, margin=1.18):
        from robot import Robot
        with contextlib.chdir(ROOT), contextlib.redirect_stdout(io.StringIO()):  # models load by relative path
            self.robot = Robot(robot_name, 'id_clf_qp')
        self.name, self.n_inputs = robot_name, self.robot.nu
        m = self.model = self.robot.model
        self.data = mujoco.MjData(m)
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
        m.vis.global_.offheight = max(m.vis.global_.offheight, height)
        self.renderer = mujoco.Renderer(m, height, width)
        self.aspect = width / height
        self.target_mocap = m.body('target').mocapid[0]
        robot_bodies = {b for b in range(1, m.nbody) if m.body_mocapid[b] < 0}
        self.geoms = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] in robot_bodies])
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth, self.camera.elevation = VIEWS[robot_name]
        if frame_run is not None:
            self.frame(frame_run, margin)
        # show only the tracked site, green, sized to the view
        self.opt = mujoco.MjvOption()
        self.opt.sitegroup[:] = 0
        sid = m.site(self.robot.task_site_name).id
        m.site_group[sid] = 5
        self.opt.sitegroup[5] = 1
        m.site_rgba[sid] = TRACKED_RGBA
        m.site_size[sid, 0] = 0.012 * self.camera.distance
        m.geom_rgba[m.geom('target_vis').id] = TARGET_RGBA

    def frame(self, run, margin):
        """Point the camera so the robot (sampled along the run) and all targets fill the view."""
        targets = np.asarray(SEQUENCE_TARGETS[self.name], float)
        pts, rad = [targets], [np.full(len(targets), self.model.geom_rbound[self.model.geom('target_vis').id])]
        for t in np.arange(0.0, run['qpos_time'][-1], 0.5):
            self.data.qpos[:] = _state_at(run, t)[0]
            mujoco.mj_kinematics(self.model, self.data)
            pts.append(self.data.geom_xpos[self.geoms])
            rad.append(self.model.geom_rbound[self.geoms])
        pts, rad = np.vstack(pts), np.concatenate(rad)
        a, e = np.radians(self.camera.azimuth), np.radians(self.camera.elevation)
        fwd = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        right = np.array([np.sin(a), -np.cos(a), 0.0])
        up = np.cross(right, fwd)
        lo = lambda v: (v - rad).min()  # noqa: E731  (extent including each geom's bounding radius)
        hi = lambda v: (v + rad).max()  # noqa: E731
        pr, pu, pf = pts @ right, pts @ up, pts @ fwd
        self.camera.lookat[:] = ((lo(pr) + hi(pr)) / 2 * right + (lo(pu) + hi(pu)) / 2 * up
                                 + (lo(pf) + hi(pf)) / 2 * fwd)
        half_fov = np.radians(self.model.vis.global_.fovy) / 2
        need_h = (hi(pu) - lo(pu)) / 2 / np.tan(half_fov)
        need_w = (hi(pr) - lo(pr)) / 2 / (np.tan(half_fov) * self.aspect)
        self.camera.distance = margin * max(need_h, need_w) + (hi(pf) - lo(pf)) / 2

    def render(self, qpos, target):
        self.data.qpos[:] = qpos
        self.data.mocap_pos[self.target_mocap] = target
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.opt)
        return self.renderer.render()

    def close(self):
        self.renderer.close()


def _state_at(run, t):
    """qpos and logged target at simulated time t (the last logged state once a run has stopped)."""
    k = min(np.searchsorted(run['qpos_time'], t), len(run['qpos_time']) - 1)
    j = min(np.searchsorted(run['sim_time'], t), len(run['sim_time']) - 1)
    return run['qpos'][k], run['xd'][j]


def _target_at(robot, t):
    targets = SEQUENCE_TARGETS[robot]
    return np.asarray(targets[min(int(t / SEQUENCE_HOLD_SECONDS), len(targets) - 1)])


def _hold_label(robot, t):
    k = min(int(t / SEQUENCE_HOLD_SECONDS), len(SEQUENCE_TARGETS[robot]) - 1)
    return f'{k + 1}' if k < 4 else "1'"


def _swept(full, dim, cols, frac):
    """A chart revealed up to frac of its time axis, with a cursor line."""
    x = int(round(cols[0] + frac * (cols[1] - cols[0])))
    img = dim.copy()
    img[:, :x] = full[:, :x]
    img[:, max(0, x - 1):x + 2] = 255
    return img


def _strip_chart(runs, robot, w, h, t_end):
    """Task error of every controller against time (log scale); (full, dimmed, (x0, x1)) images."""
    fig = style.figure(w, h)
    ax = fig.add_axes([0.055, 0.22, 0.93, 0.72])
    for control, label in CONTROLLERS:
        run = runs[control]
        t, err = run['sim_time'], 1e3 * np.linalg.norm(run['x'] - run['xd'], axis=1)
        lw, z = (3.0, 5) if control == 'id_clf_qp' else (1.8, 3)
        ax.plot(t, np.clip(err, 0.1, None), color=style.CONTROL_COLORS[control], lw=lw, zorder=z, label=label)
        if np.isfinite(run['stopped_at']) and len(t):
            ax.plot(t[-1], np.clip(err[-1], 0.1, None), 'x', color=style.CONTROL_COLORS[control], ms=14, mew=3)
    ax.axhline(20, color=MUTED, ls='--', lw=1.2)
    ax.text(t_end * 0.995, 24, 'convergence threshold, 20 mm', color=MUTED, fontsize=14, ha='right', va='bottom')
    for k in range(1, len(SEQUENCE_TARGETS[robot])):
        ax.axvline(k * SEQUENCE_HOLD_SECONDS, color=GRID_LINE, lw=1)
    ax.set_yscale('log')
    ax.set_ylim(0.1, 2000)
    ax.set_xlim(0, t_end)
    ax.set_ylabel('task error (mm)')
    ax.set_xlabel('simulated time (s)')
    fig.canvas.draw()
    x0, x1 = ax.transData.transform((0, 1))[0], ax.transData.transform((t_end, 1))[0]
    full = style.to_rgb(fig)
    dim = style.blend(full, np.full_like(full, _rgb(PANEL)), 0.72)
    return full, dim, (x0, x1)


# layout: ours large on the left, the four baselines in a 2x2 grid on the right, the chart below
MX, TY = 30, 112
BIG = (930, 566)
SMALL = (450, 273)
GAP = 20


def _tile_boxes():
    boxes = {CONTROLLERS[0][0]: (MX, TY, *BIG)}
    x1 = MX + BIG[0] + GAP
    for k, (control, _) in enumerate(CONTROLLERS[1:]):
        boxes[control] = (x1 + (k % 2) * (SMALL[0] + GAP), TY + (k // 2) * (SMALL[1] + GAP), *SMALL)
    return boxes


def sim_frames(cache, robot, label, text, speed=4.0, tail=1.5):
    """Frames for one robot: header, controller tiles with set-point dots, strip chart with cursor."""
    runs = {c: load_run(cache, robot, c) for c, _ in CONTROLLERS}
    status = {c: hold_status(runs[c], robot) for c, _ in CONTROLLERS}
    t_end = len(SEQUENCE_TARGETS[robot]) * SEQUENCE_HOLD_SECONDS
    big = Scene(robot, *BIG, frame_run=runs['id_clf_qp'])
    small = Scene(robot, *SMALL, frame_run=runs['id_clf_qp'])
    boxes = _tile_boxes()
    cy = TY + BIG[1] + 58
    cw, ch = W - 2 * MX, H - cy - 18
    chart_full, chart_dim, cols = _strip_chart(runs, robot, cw, ch, t_end)
    n = int(t_end / speed * FPS) + int(tail * FPS)

    header = Image.new('RGB', (W, H), _rgb(BG))
    d = ImageDraw.Draw(header)
    d.text((MX, 20), f'SIMULATION  ·  {label.upper()}', font=font(24, True), fill=_rgb(ACCENT))
    d.text((MX, 52), text['subtitle'].format(n_dof=big.model.nv, n_in=big.n_inputs), font=font(32), fill=_rgb(FG))
    d.text((W - MX, 56), f'{speed:g}x speed', font=font(26), fill=_rgb(MUTED), anchor='ra')
    base = np.asarray(header).copy()
    f_name, f_small, f_big = font(26, True), font(22), font(30, True)

    def gen():
        frozen = {}
        for i in range(n):
            t = min(i / FPS * speed, t_end)
            img = base.copy()
            for control, _ in CONTROLLERS:
                x0, y0, tw, th = boxes[control]
                scene = big if control == 'id_clf_qp' else small
                run = runs[control]
                stopped = np.isfinite(run['stopped_at']) and t >= run['stopped_at']
                if stopped and control not in frozen:
                    q, x = _state_at(run, run['stopped_at'] - 1e-6)
                    g = scene.render(q, x).mean(axis=2, keepdims=True)
                    frozen[control] = (np.repeat(g, 3, axis=2) * 0.45).astype(np.uint8)
                tile = frozen[control] if stopped else scene.render(_state_at(run, t)[0], _target_at(robot, t))
                img[y0:y0 + th, x0:x0 + tw] = tile
            img[cy:cy + ch, MX:MX + cw] = _swept(chart_full, chart_dim, cols, t / t_end)
            pil = Image.fromarray(img)
            d = ImageDraw.Draw(pil)
            for control, cname in CONTROLLERS:
                x0, y0, tw, th = boxes[control]
                color = _rgb(style.CONTROL_COLORS[control])
                ours = control == 'id_clf_qp'
                if ours:
                    d.rectangle([x0 - 3, y0 - 3, x0 + tw + 2, y0 + th + 2], outline=color, width=3)
                f_label = font(32, True) if ours else f_name
                lb = d.textbbox((x0 + 12, y0 + 8), cname, font=f_label)
                d.rectangle([x0, y0, lb[2] + 12, lb[3] + 8], fill=_rgb(BG))
                d.text((x0 + 12, y0 + 8), cname, font=f_label, fill=color)
                run = runs[control]
                if np.isfinite(run['stopped_at']) and t >= run['stopped_at']:
                    d.text((x0 + tw / 2, y0 + th / 2), 'diverged', font=f_big, fill=_rgb(BAD), anchor='mm')
                    d.text((x0 + tw / 2, y0 + th / 2 + 36), f't = {run["stopped_at"]:.1f} s', font=f_small,
                           fill=_rgb(FG), anchor='mm')
                # one dot per set point, filled at the end of its hold: green converged, red not
                r = 10 if ours else 8
                for h, (_, ok) in enumerate(status[control]):
                    cx, cyd = x0 + 20 + (3 * r) * h, y0 + th - 20
                    box = [cx - r, cyd - r, cx + r, cyd + r]
                    if t >= (h + 1) * SEQUENCE_HOLD_SECONDS - 1e-9:
                        d.ellipse(box, fill=_rgb(GOOD if ok else BAD))
                    else:
                        d.ellipse(box, outline=_rgb(MUTED), width=2)
            d.text((MX, TY + BIG[1] + 16), text['dots'], font=f_small, fill=_rgb(MUTED))
            d.text((W - MX, TY + BIG[1] + 16), f't = {t:4.1f} s     target P{_hold_label(robot, t)}', font=font(24),
                   fill=_rgb(FG), anchor='ra')
            yield np.asarray(pil)
        big.close()
        small.close()

    return style.fade(gen(), n, 0.4, 0.4), n


def intro_frames(cache, text, speed=4.0, duration=12.0, limits_at=5.0):
    """The three robots running their sequence under Soft ID-CLF-QP, with joint and actuator counts.

    text: kicker, title, joints (robot -> label, may use {nv}), limits (lines shown from limits_at s on).
    """
    pw, ph, gap, ty = 600, 500, 30, 205
    x_start = (W - 3 * pw - 2 * gap) // 2
    head = Image.new('RGB', (W, H), _rgb(BG))
    d = ImageDraw.Draw(head)
    d.text((x_start, 62), text['kicker'].upper(), font=font(24, True), fill=_rgb(ACCENT))
    d.text((x_start, 98), text['title'], font=font(54, True), fill=_rgb(FG))
    runs, scenes = {}, {}
    for k, (robot, label) in enumerate(ROBOTS):
        runs[robot] = load_run(cache, robot, 'id_clf_qp')
        scenes[robot] = scene = Scene(robot, pw, ph, frame_run=runs[robot], margin=1.08)
        cx = x_start + k * (pw + gap) + pw / 2
        d.text((cx, ty + ph + 16), label, font=font(40, True), fill=_rgb(FG), anchor='ma')
        n_in = scene.n_inputs
        d.text((cx, ty + ph + 68), f'{n_in} actuator{"s" if n_in > 1 else ""}', font=font(32, True),
               fill=_rgb(ACCENT), anchor='ma')
        d.text((cx, ty + ph + 110), text['joints'][robot].format(nv=scene.model.nv), font=font(26),
               fill=_rgb(MUTED), anchor='ma')
    base = np.asarray(head).copy()
    limits = Image.new('RGB', (W, H), (0, 0, 0))
    mask = Image.new('L', (W, H), 0)
    by0, by1 = ty + ph + 165, H - 22
    for img, fill, edge in ((limits, _rgb(PANEL), _rgb(ACCENT)), (mask, 255, 255)):
        ImageDraw.Draw(img).rounded_rectangle([x_start, by0, W - x_start, by1], radius=14, fill=fill, outline=edge,
                                              width=2)
    dl, dm = ImageDraw.Draw(limits), ImageDraw.Draw(mask)
    lines = text['limits']
    for j, line in enumerate(lines):
        y = (by0 + by1) / 2 + (j - (len(lines) - 1) / 2) * 44
        dl.text((W / 2, y), line, font=font(30), fill=_rgb(FG), anchor='mm')
        dm.text((W / 2, y), line, font=font(30), fill=255, anchor='mm')
    limits = np.asarray(limits).astype(np.float32)
    mask = np.asarray(mask).astype(np.float32)[..., None] / 255.0
    n = int(duration * FPS)

    def gen():
        for i in range(n):
            t = i / FPS * speed
            img = base.copy()
            for k, (robot, _) in enumerate(ROBOTS):
                x0 = x_start + k * (pw + gap)
                img[ty:ty + ph, x0:x0 + pw] = scenes[robot].render(_state_at(runs[robot], t)[0], _target_at(robot, t))
            a = np.clip((i / FPS - limits_at) / 0.5, 0.0, 1.0) * mask
            if a.any():
                img = (img * (1 - a) + limits * a).astype(np.uint8)
            yield img
        for scene in scenes.values():
            scene.close()

    return style.fade(gen(), n, 0.4, 0.4), n
