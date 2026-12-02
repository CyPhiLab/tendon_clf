"""Text cards and caption overlays, drawn with matplotlib (mathtext for equations, no LaTeX needed)."""

from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

import style
from style import ACCENT, BG, FG, GRID, MUTED, PANEL


def _kicker(fig, text, y=0.9):
    fig.text(0.07, y, text.upper(), color=ACCENT, fontsize=22, fontweight='bold', va='center')


def title_overlay(title, authors, affiliation=''):
    fig = style.figure(transparent=True)
    fig.patches.append(FancyBboxPatch((0.08, 0.28), 0.84, 0.46, boxstyle='round,pad=0.0,rounding_size=0.02',
                                      transform=fig.transFigure, fc=BG, ec='none', alpha=0.74))
    fig.text(0.5, 0.585, title, ha='center', va='center', fontsize=60, color=FG, fontweight='bold', linespacing=1.15)
    fig.text(0.5, 0.415, authors, ha='center', va='center', fontsize=32, color=FG)
    if affiliation:
        fig.text(0.5, 0.345, affiliation, ha='center', va='center', fontsize=24, color=MUTED)
    return style.to_rgba(fig)


def qp_states(kicker, title, rows):
    """Build-up states of the annotated QP: the program on the left, what each part does on the right.

    rows: (prefix, math, label, sub or None, group); the prefix ('min', 's.t.') sits in its own column so the
    terms line up. Rows of one group appear together, groups in order.
    """
    ys, y = [], 0.665
    for _, _, _, sub, group in rows:
        ys.append(y)
        y -= 0.135 if sub else 0.105
    states = []
    for shown in range(-1, max(r[4] for r in rows) + 1):
        fig = style.figure()
        _kicker(fig, kicker)
        fig.text(0.07, 0.82, title, color=FG, fontsize=50, fontweight='bold', va='center')
        fig.add_artist(Line2D([0.525, 0.525], [ys[-1] - 0.06, ys[0] + 0.05], color=GRID, lw=2))
        for (prefix, math, label, sub, group), yy in zip(rows, ys):
            if group > shown:
                continue
            if prefix:
                fig.text(0.07, yy, prefix, color=FG, fontsize=38, va='center')
            fig.text(0.145, yy, math, color=FG, fontsize=38, va='center')
            fig.text(0.548, yy + (0.022 if sub else 0), label, color=FG, fontsize=30, va='center')
            if sub:
                fig.text(0.548, yy - 0.028, sub, color=MUTED, fontsize=23, va='center')
        states.append(style.to_rgb(fig))
    return states


def summary_state(title, robots, rows, note):
    """Table card. rows: (label, color, [cell per robot], highlight)."""
    fig = style.figure()
    _kicker(fig, 'Simulation summary')
    fig.text(0.07, 0.82, title, color=FG, fontsize=46, fontweight='bold', va='center')
    x0, dx = 0.40, 0.17
    y0, dy = 0.66, 0.085
    for j, r in enumerate(robots):
        fig.text(x0 + j * dx, y0, r, color=MUTED, fontsize=30, ha='center', va='center')
    for i, (label, color, cells, highlight) in enumerate(rows):
        y = y0 - (i + 1) * dy
        if highlight:
            fig.patches.append(FancyBboxPatch((0.08, y - dy * 0.42), 0.84, dy * 0.84,
                                              boxstyle='round,pad=0.0,rounding_size=0.01', transform=fig.transFigure,
                                              fc=PANEL, ec=ACCENT, lw=2))
        fig.text(0.10, y, label, color=color, fontsize=32, va='center', fontweight='bold' if highlight else 'normal')
        for j, c in enumerate(cells):
            fig.text(x0 + j * dx, y, c, color=FG if highlight else MUTED, fontsize=32, ha='center', va='center')
    fig.text(0.07, 0.08, note, color=MUTED, fontsize=22, va='center')
    return style.to_rgb(fig)


def plain_state(kicker, title, lines):
    fig = style.figure()
    if kicker:
        _kicker(fig, kicker, y=0.62)
    fig.text(0.5, 0.5, title, color=FG, fontsize=54, fontweight='bold', ha='center', va='center')
    for k, line in enumerate(lines):
        fig.text(0.5, 0.40 - 0.065 * k, line, color=MUTED, fontsize=30, ha='center', va='center')
    return style.to_rgb(fig)
