"""Hardware footage segments and the paper's Fig. 4 data (mean +/- std over ten sequential runs)."""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import cards
import style
from encode import read_clip
from style import BG, FG, FPS, H, MUTED, PANEL, W, XYZ

ROOT = Path(__file__).resolve().parents[2]
HW_FIGS = ROOT / 'tools' / 'hardware_figs'
PAPER_FIG = HW_FIGS / 'figures' / 'fig_hw_clf_best10.png'   # used when the runs behind it are not on this machine
SS_WINDOW = 2.0   # s at the end of each hold (paper: steady state = last 2 s)
HOLD = 10.0


def _process(path):
    os.chdir(ROOT)
    sys.path.insert(0, str(HW_FIGS))
    import make_clf_fig as mcf
    with __import__('contextlib').suppress(OSError):
        os.nice(10)
    return mcf.process(Path(path), mcf.PROFILE['beta'], mcf.PROFILE['e'])


def _ss_error(run):
    t, err = run['grid'], np.linalg.norm(run['tip'] - run['target'], axis=1)
    holds = [err[(t >= k * HOLD - SS_WINDOW) & (t < k * HOLD)] for k in range(1, 6)]
    return np.mean([h.mean() for h in holds if len(h)]) if any(len(h) for h in holds) else np.inf


def hw_data(cache, runs=None, n_best=10, jobs=2):
    """Mean/std traces of the hardware sequence runs, cached in cache/hw_fig4.npz.

    runs: explicit run paths; default, the n_best complete runs (all targets, no fault) in ekf_results/real
    with the lowest steady-state error, as in fig_hw_clf_best10.
    """
    import hashlib
    key = hashlib.sha1('|'.join(sorted(Path(r).name for r in runs or [])).encode()).hexdigest()[:8]
    out = Path(cache) / f'hw_fig4_{key}.npz'
    if out.exists():
        d = np.load(out, allow_pickle=False)
        return {k: d[k] for k in d.files}
    sys.path.insert(0, str(HW_FIGS))
    import make_clf_fig as mcf
    style.apply()
    paths = [Path(p) for p in runs] if runs else mcf.complete_runs()
    if not paths:
        print(f'[hardware] no complete sequential runs in {mcf.REAL_DIR}; using the committed figure {PAPER_FIG.name}')
        return None
    print(f'[hardware] processing {len(paths)} runs', flush=True)
    with ProcessPoolExecutor(jobs) as ex:
        processed = list(ex.map(_process, paths))
    if not runs:
        processed = sorted(processed, key=_ss_error)[:n_best]
    names = [r['name'] for r in processed]
    print('[hardware] runs used:\n  ' + '\n  '.join(names))
    n = min(len(r['grid']) for r in processed)
    t = processed[0]['grid'][:n]
    V = np.stack([r['V'][:n] for r in processed])
    tip = np.stack([r['tip'][:n] for r in processed])
    target = np.median(np.stack([r['target'][:n] for r in processed]), axis=0)
    ss = np.array([_ss_error(r) for r in processed])
    data = dict(t=t, V_mean=V.mean(0), V_std=V.std(0, ddof=1), tip_mean=tip.mean(0), tip_std=tip.std(0, ddof=1),
                target=target, names=np.array(names), ss_mm=1e3 * ss)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **data)
    print(f'[hardware] mean steady-state error of these runs: {1e3 * ss.mean():.1f} mm')
    return data


def _panels(data, w, h):
    """Static Fig. 4 panels: (full, dimmed) images and the pixel columns of t = t0 and t = t1."""
    fig = style.figure(w, h)
    ax_v = fig.add_axes([0.16, 0.60, 0.80, 0.33])
    ax_x = fig.add_axes([0.16, 0.10, 0.80, 0.40], sharex=ax_v)
    t = data['t']
    ax_v.fill_between(t, data['V_mean'] - data['V_std'], data['V_mean'] + data['V_std'], color=XYZ[2], alpha=0.3, lw=0)
    ax_v.plot(t, data['V_mean'], color=XYZ[2], lw=2)
    ax_v.set_ylabel(r'$V(t)/V(0)$')
    ax_v.set_ylim(0, 1.05)
    ax_v.set_title('Lyapunov function', color=FG, loc='left')
    for i, c in enumerate('xyz'):
        m, s = data['tip_mean'][:, i], data['tip_std'][:, i]
        ax_x.fill_between(t, m - s, m + s, color=XYZ[i], alpha=0.3, lw=0)
        ax_x.plot(t, m, color=XYZ[i], lw=2, label=c)
        ax_x.plot(t, data['target'][:, i], '--', color=XYZ[i], lw=1.4)
    ax_x.set_ylabel('task position (m)')
    ax_x.set_xlabel('time (s)')
    ax_x.set_title('marker vs target (dashed)', color=FG, loc='left')
    ax_x.legend(ncol=3, loc='lower left', fontsize=14)
    ax_x.set_xlim(t[0], t[-1])
    fig.canvas.draw()
    x0 = ax_x.transData.transform((t[0], 0))[0]
    x1 = ax_x.transData.transform((t[-1], 0))[0]
    full = style.to_rgb(fig)
    dim = style.blend(full, np.full_like(full, np.array([int(PANEL[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)), 0.72)
    return full, dim, (x0, x1)


def _figure_panels(png, w, h):
    """The paper figure as panels: (full, dimmed, axis columns), fitted into w x h on the video background."""
    from PIL import Image
    im = Image.open(png).convert('RGBA')
    white = Image.new('RGBA', im.size, (255, 255, 255, 255))
    im = Image.alpha_composite(white, im).convert('RGB')
    gray = np.asarray(im.convert('L'))
    # the axis box: the outermost columns that are dark along most of the plot height
    dark_cols = np.nonzero((gray < 110).mean(axis=0) > 0.45)[0]
    c0, c1 = dark_cols.min(), dark_cols.max()
    scale = min(w / im.width, h / im.height)
    im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
    full = np.zeros((h, w, 3), np.uint8)
    full[:] = np.array([int(BG[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)
    y0, x0 = (h - im.height) // 2, (w - im.width) // 2
    full[y0:y0 + im.height, x0:x0 + im.width] = np.asarray(im)
    dim = full.copy()
    dim[y0:y0 + im.height, x0:x0 + im.width] = style.blend(np.asarray(im), np.full_like(np.asarray(im), 40), 0.6)
    return full, dim, (x0 + c0 * scale, x0 + c1 * scale, y0, y0 + im.height)


def _swept(full, dim, cols, frac):
    """Panels revealed up to frac of the time axis, with a cursor line."""
    x = int(round(cols[0] + frac * (cols[1] - cols[0])))
    r0, r1 = (cols[2], cols[3]) if len(cols) > 2 else (0, full.shape[0])
    img = dim.copy()
    img[:, :x] = full[:, :x]
    img[r0:r1, max(0, x - 1):x + 2] = 255
    return img


def title_frames(movie, text, duration=5.0):
    over = cards.title_overlay(*text)
    clip = read_clip(movie, W, H, start=2.0, duration=duration, speed=0.75)
    frames = (style.overlay((f * 0.55).astype(np.uint8), over) for f in clip)
    return style.fade(frames, int(duration * FPS), 0.6, 0.4), int(duration * FPS)


def hardware_frames(movie, data, text, speed=2.0, start=0.0, duration=None):
    """Footage (left) with the Fig. 4 panels swept alongside (right), plus header and caption."""
    vw, vh = 1040, 780          # 4:3 crop of the 16:9 footage, the robot fills it
    x0, y0, gap = 40, 120, 30
    pw, ph = W - 2 * x0 - vw - gap, vh
    full, dim, cols = _panels(data, pw, ph) if data is not None else _figure_panels(PAPER_FIG, pw, ph)
    duration = duration or (46.9 / speed)
    n = int(duration * FPS)
    header = style.figure(W, H, transparent=True)
    header.text(0.035, 0.955, text['kicker'].upper(), color=style.ACCENT, fontsize=22, fontweight='bold', va='center')
    header.text(0.035, 0.915, text['title'], color=FG, fontsize=30, va='center')
    header.text((x0 + vw - 14) / W, 1 - (y0 + 26) / H, f'{speed:g}x speed', color=FG, fontsize=24, ha='right',
                va='center', bbox=dict(boxstyle='round,pad=0.35', fc=BG, ec='none', alpha=0.7))
    header.text((x0 + vw + gap + pw / 2) / W, 1 - (y0 + vh + 30) / H, text['data_note'], color=MUTED, fontsize=20,
                ha='center', va='center')
    header.text(0.5, 1 - (y0 + vh + 100) / H, text['caption'], color=FG, fontsize=34, ha='center', va='center')
    over = style.to_rgba(header)
    xp = x0 + vw + gap
    base = np.zeros((H, W, 3), np.uint8)
    base[:] = np.array([int(BG[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)

    def gen():
        for i, f in enumerate(read_clip(movie, vw, vh, start=start, duration=duration, speed=speed)):
            img = base.copy()
            img[y0:y0 + vh, x0:x0 + vw] = f
            img[y0:y0 + ph, xp:xp + pw] = _swept(full, dim, cols, min(1.0, i / max(1, n - 1)))
            yield style.overlay(img, over)
    return style.fade(gen(), n, 0.4, 0.5), n
