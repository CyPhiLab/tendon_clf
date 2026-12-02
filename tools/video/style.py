"""Shared look for the project video: frame size, colours, fonts, and matplotlib-to-frame helpers."""

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

W, H, FPS = 1920, 1080, 30
DPI = 100

BG = '#0e1014'
PANEL = '#171a20'
FG = '#f2f2f0'
MUTED = '#a3a7ae'
GRID = '#2a2e36'
ACCENT = '#eda100'          # Soft ID-CLF-QP (ours)
XYZ = ('#4f93e6', '#f07a46', '#2cc18b')   # brighter versions of the paper's x/y/z colours, for a dark background
HOLD_COLORS = ('#4f93e6', '#2cc18b', '#eda100', '#e87ba4', '#9b8ae0')
CONTROL_COLORS = {'id_clf_qp': ACCENT, 'impedance': '#4f93e6', 'uosc': '#e87ba4',
                  'impedance_QP': '#2cc18b', 'clf_qp': '#9aa0a8'}

RC = {
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'STIX Two Text', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'text.color': FG, 'axes.labelcolor': FG, 'axes.edgecolor': MUTED,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.facecolor': PANEL,
    'figure.facecolor': BG, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'font.size': 16, 'axes.titlesize': 18, 'legend.frameon': False,
}


def apply():
    """(Re)apply the video's rcParams; importing the paper's figure modules replaces them."""
    plt.rcParams.update(RC)


apply()


def figure(w=W, h=H, transparent=False):
    apply()
    fig = plt.figure(figsize=(w / DPI, h / DPI), dpi=DPI)
    if transparent:
        fig.patch.set_alpha(0.0)
    return fig


def to_rgb(fig, close=True):
    """Rasterise a figure to an HxWx3 uint8 array."""
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    if close:
        plt.close(fig)
    return img


def to_rgba(fig, close=True):
    """Rasterise a (transparent) figure to an HxWx4 float array in [0, 1] for overlays."""
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba()).astype(np.float32) / 255.0
    if close:
        plt.close(fig)
    return img


def overlay(frame, rgba, alpha=1.0):
    """Alpha-composite an RGBA float overlay onto a uint8 RGB frame."""
    a = rgba[..., 3:4] * alpha
    out = frame.astype(np.float32) * (1 - a) + rgba[..., :3] * 255.0 * a
    return out.astype(np.uint8)


def blend(a, b, w):
    return (a.astype(np.float32) * (1 - w) + b.astype(np.float32) * w).astype(np.uint8)


def fade(frames, n_frames, fade_in=0.4, fade_out=0.4):
    """Fade a frame iterator in from and out to black (n_frames: its known length)."""
    fi, fo = int(fade_in * FPS), int(fade_out * FPS)
    for i, f in enumerate(frames):
        w = 1.0
        if fi and i < fi:
            w = (i + 1) / fi
        if fo and i >= n_frames - fo:
            w = min(w, (n_frames - i) / fo)
        yield f if w >= 1.0 else (f.astype(np.float32) * w).astype(np.uint8)


def build(states, times, duration, xfade=0.4):
    """Frames that show states[i] from times[i] on, cross-fading xfade s into each new state."""
    n = int(round(duration * FPS))
    for i in range(n):
        t = i / FPS
        k = max(j for j, t0 in enumerate(times) if t0 <= t) if t >= times[0] else 0
        w = min(1.0, (t - times[k]) / xfade) if k > 0 else 1.0
        yield states[k] if w >= 1.0 else blend(states[k - 1], states[k], w)


def hold(frame, duration):
    for _ in range(int(round(duration * FPS))):
        yield frame
