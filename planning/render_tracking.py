"""Render several controllers tracking one plan, 2x2 grid: each panel shows that controller's robot, the planned tip path
(grey), the controller's tip trail (orange) and the plan's current tip point (red target), with the live distance
from the plan. Inputs: a plan.npz and trace_track_<variant>.npz files with joint angles (planning/track_plan.py --log-qpos).

Usage (repo root; MUJOCO_GL=egl): uv run python -u planning/render_tracking.py PLAN.npz TITLE OUT.mp4 LABEL=TRACE.npz [...]
Example: track_plan.py PLAN "ID-CLF-QP" "CLF-QP" --log-qpos --out D, then
         render_tracking.py PLAN "wp7" D/wp7.mp4 "Ours=D/trace_track_ID-CLF-QP.npz" "CLF-QP=D/trace_track_CLF-QP.npz"
"""
import subprocess, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from render_plans import TrailScene, GREY, ORANGE  # noqa: E402


def main():
    plan, title, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    runs = []
    for arg in sys.argv[4:]:
        label, f = arg.split('=', 1)
        z = np.load(f); runs.append((label, dict(t=z['t'], x=z['x'], qpos=z['qpos'], qpos_t=z['qpos_t'])))
    P = np.load(plan); pt = P['t']; T = min(pt[-1], min(r['t'][-1] for _, r in runs))
    from PIL import Image, ImageDraw, ImageFont
    fnt = lambda s: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', s)  # noqa: E731
    big, small = fnt(22), fnt(16)
    PW, PH, HEAD, FPS = 560, 420, 50, 20
    q_all = np.vstack([P['qpos'][::10]] + [r['qpos'][::25] for _, r in runs]); tt = 0.5 * np.arange(len(q_all))
    frame_run = dict(qpos=q_all, qpos_time=tt, sim_time=tt, xd=np.tile(P['x_plan'][0], (len(q_all), 1)))
    scenes = [TrailScene('spirob_horz', PW, PH, frame_run=frame_run) for _ in runs]
    cols = 2; rows = (len(runs) + 1) // 2
    W, H = cols * PW, rows * PH + HEAD
    proc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                             '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '22', '-pix_fmt', 'yuv420p',
                             '-movflags', '+faststart', str(out)], stdin=subprocess.PIPE)
    plan_line = P['x_plan'][::5]
    stills, t0 = [], time.time()
    still_times = np.linspace(0, T, 7)[1:]
    for t in np.arange(0.0, T, 1.0 / FPS):
        canvas = Image.new('RGB', (W, H), (24, 26, 31)); d = ImageDraw.Draw(canvas)
        d.text((12, 12), f'{title}   t = {t:4.1f} s     grey: plan   orange: controller tip   red: plan tip now',
               fill=(230, 230, 230), font=small)
        xp = np.array([np.interp(t, pt, P['x_plan'][:, j]) for j in range(3)])
        for i, ((label, r), sc) in enumerate(zip(runs, scenes)):
            kq = min(len(r['qpos_t']) - 1, np.searchsorted(r['qpos_t'], t))
            kx = min(len(r['t']) - 1, np.searchsorted(r['t'], t))
            trail = r['x'][:kx + 1:8]
            img = sc.render(r['qpos'][kq], xp, lines=[(plan_line, GREY, 0.6), (trail, ORANGE, 1.0)])
            x0, y0 = (i % cols) * PW, HEAD + (i // cols) * PH
            canvas.paste(Image.fromarray(img), (x0, y0))
            e = np.linalg.norm(r['x'][kx] - xp)
            col = (30, 150, 100) if e < 0.01 else ((200, 140, 30) if e < 0.03 else (200, 50, 55))
            d.text((x0 + 10, y0 + 8), label, fill=(25, 25, 30), font=big)
            d.text((x0 + 10, y0 + 38), f'distance from plan {1e3 * e:6.1f} mm', fill=col, font=small)
        proc.stdin.write(np.asarray(canvas).tobytes())
        if any(abs(t - s) < 0.5 / FPS for s in still_times):
            stills.append(canvas.resize((W // 2, H // 2)))
    proc.stdin.close(); proc.wait()
    for sc in scenes: sc.close()
    sheet = Image.new('RGB', (W // 2 * 3, H // 2 * 2), (24, 26, 31))
    for n, im in enumerate(stills[:6]):
        sheet.paste(im, ((n % 3) * (W // 2), (n // 3) * (H // 2)))
    sheet.save(out.with_suffix('.png'))
    print(f'wrote {out} and {out.with_suffix(".png")} ({time.time() - t0:.0f} s wall)', flush=True)


if __name__ == '__main__':
    main()
