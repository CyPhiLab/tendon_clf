"""Render the planned trajectories: for each desired path, the mjtrajopt plan and the MJPC plan side by side (replayed
from the plans' joint angles), with the desired path (grey), the planned tip trail (orange) and the moving desired point
(red target). Writes one MP4 per desired path and an overview sheet (final frame of every path).

Usage (repo root; renders on the GPU with MUJOCO_GL=egl): uv run python -u planning/render_plans.py [--paths wp0 wp1 ...] [--out DIR] [--fps 20]
"""
import argparse, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import mujoco
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tools' / 'video'))
from render_sim import Scene  # noqa: E402
PLANS = ROOT / 'results' / 'planning' / 'plans'
TUNE = ['wp0', 'wp1', 'wp2', 'circle', 'fig8', 'line', 'paper']
HELD = ['wp3', 'wp4', 'wp5', 'wp6', 'wp7', 'wp8', 'circle_h', 'fig8_h']
GREY, ORANGE, BLUE = (0.75, 0.75, 0.78, 0.55), (1.0, 0.55, 0.1, 1.0), (0.3, 0.6, 1.0, 1.0)




def plans_for(p):
    s = 'heldout' if p in HELD else 'tuning'
    return tuple((PLANS / s / pl / f'{p}.npz') if (PLANS / s / pl / f'{p}.npz').exists() else None for pl in ('mjtrajopt', 'mjpc'))


class TrailScene(Scene):
    def render(self, qpos, target, lines=()):
        self.data.qpos[:] = qpos
        self.data.mocap_pos[self.target_mocap] = target
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.opt)
        scn = self.renderer.scene
        w = 0.0025 * self.camera.distance
        for pts, rgba, width in lines:
            for a, b in zip(pts[:-1], pts[1:]):
                if scn.ngeom >= scn.maxgeom or np.linalg.norm(b - a) < 1e-6:
                    continue
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), np.array(rgba, np.float32))
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, w * width, a, b)
                scn.ngeom += 1
        return self.renderer.render()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--paths', nargs='*', default=TUNE + HELD)
    ap.add_argument('--out', default=os.environ.get('RUN_DIR', '.'))
    ap.add_argument('--fps', type=int, default=20)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from PIL import Image, ImageDraw, ImageFont
    fnt = lambda s: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', s)  # noqa: E731
    big, small = fnt(22), fnt(16)
    PW, PH, HEAD = 560, 480, 50
    finals = []
    for p in a.paths:
        files = plans_for(p)
        plans = [(name, np.load(f)) for name, f in zip(('mjtrajopt plan', 'MJPC plan'), files) if f is not None]
        if not plans:
            print(f'{p}: no plans found'); continue
        T = min(P['t'][-1] for _, P in plans)
        # one camera framing for both panels: the robot along both plans
        q_all = np.vstack([P['qpos'][::10] for _, P in plans]); tt = 0.5 * np.arange(len(q_all))
        frame_run = dict(qpos=q_all, qpos_time=tt, sim_time=tt, xd=np.tile(plans[0][1]['xd'][0], (len(q_all), 1)))
        scenes = [TrailScene('spirob_horz', PW, PH, frame_run=frame_run) for _ in plans]
        W, H = PW * len(plans), PH + HEAD
        mp4 = out / f'plan_{p}.mp4'
        proc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(a.fps),
                                 '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '22', '-pix_fmt', 'yuv420p',
                                 '-movflags', '+faststart', str(mp4)], stdin=subprocess.PIPE)
        t0 = time.time(); canvas = None
        for t in np.arange(0.0, T, 1.0 / a.fps):
            canvas = Image.new('RGB', (W, H), (24, 26, 31)); d = ImageDraw.Draw(canvas)
            d.text((12, 12), f'{p}   t = {t:4.1f} s     grey: desired path   orange: planned tip   red: desired point now',
                   fill=(230, 230, 230), font=small)
            for i, ((name, P), sc) in enumerate(zip(plans, scenes)):
                k = min(len(P['t']) - 1, int(round(t / float(P['control_dt']))))
                xd_full = P['xd'][::5]
                trail = P['x_plan'][:k + 1:2]
                img = sc.render(P['qpos'][k], P['xd'][k], lines=[(xd_full, GREY, 0.6), (trail, ORANGE, 1.0)])
                canvas.paste(Image.fromarray(img), (i * PW, HEAD))
                e = np.linalg.norm(P['x_plan'][k] - P['xd'][k])
                d.text((i * PW + 10, HEAD + 8), name, fill=(25, 25, 30), font=big)
                d.text((i * PW + 10, HEAD + 38), f'plan vs desired {1e3 * e:5.1f} mm', fill=(25, 25, 30), font=small)
            proc.stdin.write(np.asarray(canvas).tobytes())
        proc.stdin.close(); proc.wait()
        for sc in scenes: sc.close()
        finals.append((p, canvas))
        print(f'{p}: wrote {mp4} ({T:.1f} s, {time.time() - t0:.0f} s wall)', flush=True)
    # overview: final frame of every path (trails complete), two columns
    if finals:
        w, h = finals[0][1].size
        cols = 2; rows = (len(finals) + 1) // 2; s = 0.5
        sheet = Image.new('RGB', (int(cols * w * s), int(rows * h * s)), (24, 26, 31))
        for n, (p, im) in enumerate(finals):
            sheet.paste(im.resize((int(w * s), int(h * s))), (int((n % cols) * w * s), int((n // cols) * h * s)))
        sheet.save(out / 'plans_overview.png'); print(f'wrote {out / "plans_overview.png"}')


if __name__ == '__main__':
    main()
