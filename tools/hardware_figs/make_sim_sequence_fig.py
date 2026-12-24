"""Simulation set-point sequence for the three robots, in the style of the hardware CLF figure.

Usage: python tools/hardware_figs/make_sim_sequence_fig.py [--control id_clf_qp] [--name NAME]

Reads results/<robot>/<control>/sequence_<control>.csv (written by run.py / run_all.py) for the
Finger (tendon), Helix and SpiRob (spirob_horz) and plots V/V(0) for all three, each robot's task
position against its target, and, when the CSV has qvel columns, the joint velocity: mean +/- std
across the robot's hinge (angular) joints, each robot scaled by its own max(|mean| + std).
Each target hold is shaded and labelled by its target (a repeated target keeps its label), as in
fig_hw_clf_best10.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from make_clf_fig import INK, INK2, OUT, ROOT, XYZ, hold_legend, label_holds  # also applies the shared rcParams

# The paper's MyoHand is the five-fingertip hand (myohand5, 2026-12-23): its panel shows each tip's distance to its target.
ROBOTS = [('myohand5', 'MyoHand'), ('helix9', 'Helix'), ('spirob_horz', 'SpiRob')]
TIPS5 = ('thumb', 'index', 'middle', 'ring', 'little')
MODELS = {'tendon': 'mujoco_models/tendon/tendon_horz_control.xml',     # as robot.MODEL_PATH_OVERRIDES
          'helix': 'mujoco_models/helix/helix_horz_control.xml',
          'spirob_horz': 'mujoco_models/spirob/spirob_horz_control.xml',
          'helix9': 'mujoco_models/helix/helix_tendon_control.xml',
          'myohand': 'mujoco_models/myohand/myohand_control.xml',
          'myohand5': 'mujoco_models/myohand/myohand5_control.xml'}


def hinge_dofs(robot):
    """qvel indices of the hinge joints (the Helix also has slide joints, in m/s)."""
    m = mujoco.MjModel.from_xml_path(str(ROOT / MODELS[robot]))
    return np.array([m.jnt_dofadr[j] for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE])


def load(robot, control):
    path = ROOT / 'results' / robot / control / f'sequence_{control}.csv'
    with open(path) as f:
        rows = list(csv.DictReader(line for line in f if line.strip() and not line.startswith('#')))
    t = np.array([float(r['time']) for r in rows])
    qcols = sorted((c for c in rows[0] if c.startswith('qvel')), key=lambda c: int(c[4:]))
    qvel = np.array([[float(r[c]) for c in qcols] for r in rows]) if qcols else None
    if qvel is not None:
        qvel = qvel[:, hinge_dofs(robot)]
    return dict(t=t, V=np.array([float(r['lyapunov_V']) for r in rows]),
                x=np.array([json.loads(r['x_log']) for r in rows]),
                xd=np.array([json.loads(r['xd_log']) for r in rows]), qvel=qvel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--control', default='id_clf_qp')
    ap.add_argument('--name', default=None)
    args = ap.parse_args()
    name = args.name or f'fig_sim_sequence_{args.control}'
    data = {robot: load(robot, args.control) for robot, _ in ROBOTS}
    with_qdot = all(d['qvel'] is not None for d in data.values())
    if not with_qdot:
        print('no qvel columns in every CSV: leaving out the joint-velocity panel')

    # Holds from target changes (shared by all three runs). Not setpoint_index: it stays put when the
    # sequence wraps back to the first target at 40 s
    ref = data['spirob_horz']
    starts = ref['t'][np.r_[0, np.nonzero(np.any(np.diff(ref['xd'], axis=0) != 0, axis=1))[0] + 1]]
    t_end = min(d['t'][-1] for d in data.values())
    edges = np.r_[starts, t_end]
    switches = starts[1:]
    holds = label_holds(edges, ref['xd'][np.searchsorted(ref['t'], edges[:-1] + 0.05)])

    n_ax = 5 if with_qdot else 4
    fig, axes = plt.subplots(n_ax, 1, figsize=(3.5, 1.25 * n_ax), sharex=True)
    ax_v = axes[0]
    vmax = 0.0
    for k, (robot, label) in enumerate(ROBOTS):
        d = data[robot]
        ratio = d['V'] / d['V'][0]
        vmax = max(vmax, ratio.max())
        ax_v.plot(d['t'], ratio, color=XYZ[k], label=label)
    ax_v.set_ylabel(r'$V(t)/V(0)$')
    ax_v.set_ylim(0, 1.0)   # the Finger's start-up overshoot (V/V0 up to ~3.4) runs off the top
    ax_v.legend(ncol=3, loc='upper center', frameon=True, framealpha=0.9, handlelength=1.6,
                columnspacing=0.8)

    for ax, (robot, label) in zip(axes[1:4], ROBOTS):
        d = data[robot]
        if d['x'].shape[1] > 3:      # several tips (myohand5): each tip's distance to its target, and their mean
            e = 100 * np.linalg.norm((d['x'] - d['xd']).reshape(len(d['t']), -1, 3), axis=2)
            for i in range(e.shape[1]):
                ax.plot(d['t'], e[:, i], color=plt.cm.viridis(i / (e.shape[1] - 1)), lw=0.8, label=TIPS5[i])
            ax.plot(d['t'], e.mean(axis=1), color=INK, lw=1.3, label='mean')
            ax.set_ylabel(f'{label} tip error (cm)')
            ax.set_ylim(0, min(e.max(), 4.0 * max(np.median(e), 1.0)) * 1.35)
            ax.legend(ncol=6, loc='upper center', frameon=True, framealpha=0.9, handlelength=1.0, columnspacing=0.5,
                      fontsize=6)
            continue
        # Relative to the centre of the set-point loop, so loops of a few cm far from the origin (the MyoHand's
        # fingertip is ~1.5 m up) stay readable; the targets' own spread sets the scale.
        c0 = np.unique(d['xd'], axis=0).mean(axis=0)
        x, xd = 100 * (d['x'] - c0), 100 * (d['xd'] - c0)
        for i, c in enumerate('xyz'):
            ax.plot(d['t'], x[:, i], color=XYZ[i], label=f'{c} actual')
            ax.plot(d['t'], xd[:, i], '--', color=XYZ[i], lw=0.9)
        ax.set_ylabel(f'{label} (cm)')
        tlo, thi = xd.min(), xd.max()
        span = thi - tlo
        lo, hi = max(x.min(), tlo - 0.6 * span), min(x.max(), thi + 0.6 * span)   # clip the start-up transient
        lo, hi = min(lo, tlo), max(hi, thi)
        pad = 0.08 * (hi - lo)
        ax.set_ylim(lo - pad, hi + 3.2 * pad)            # head room for the legend
    first_xyz = next(ax for ax, (r, _) in zip(axes[1:4], ROBOTS) if data[r]['x'].shape[1] == 3)
    handles, labels = first_xyz.get_legend_handles_labels()
    first_xyz.legend(handles + [plt.Line2D([], [], ls='--', color=INK2)], labels + ['target'], ncol=4,
                   loc='upper center', bbox_to_anchor=(0.5, 1.0), frameon=True, framealpha=0.9,
                   handlelength=1.6, columnspacing=0.8)
    if with_qdot:
        ax_q = axes[4]
        for k, (robot, label) in enumerate(ROBOTS):
            d = data[robot]
            mean, std = d['qvel'].mean(axis=1), d['qvel'].std(axis=1)
            scale = np.max(np.abs(mean) + std)
            ax_q.fill_between(d['t'], (mean - std) / scale, (mean + std) / scale, color=XYZ[k], alpha=0.22, lw=0)
            ax_q.plot(d['t'], mean / scale, color=XYZ[k], lw=0.8, label=label)
        ax_q.set_ylabel(r'$\dot{q}/\max|\dot{q}|$')
        ax_q.set_ylim(-0.25, 0.25)   # the switch transients run off the panel; the holds stay visible
        ax_q.legend(ncol=3, loc='upper center', frameon=True, framealpha=0.9, handlelength=1.6,
                    columnspacing=0.8)
    axes[-1].set_xlabel('Time (s)')

    for ax, tag in zip(axes, '(a) (b) (c) (d) (e)'.split()):
        for _, color, a, b in holds:
            ax.axvspan(a, b, color=color, lw=0, zorder=0)
        for s in switches:
            ax.axvline(s, color=INK2, ls='--', lw=0.7, zorder=0.5)
        ax.text(0.985, 0.93 if tag != '(b)' else 0.06, tag, transform=ax.transAxes, ha='right',
                va='top' if tag != '(b)' else 'bottom', fontsize=9, color=INK,
                bbox=dict(fc='white', ec='none', pad=0.5, alpha=0.85))
    axes[-1].set_xlim(0, t_end)

    fig.align_ylabels(axes)
    fig.tight_layout(h_pad=0.4)
    hold_legend(fig, holds, 0.975)
    OUT.mkdir(exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{ext}', bbox_inches='tight', pad_inches=0.02)
    for robot, label in ROBOTS:
        d = data[robot]
        dd = (d['x'][-1] - d['xd'][-1]).reshape(-1, 3)
        err = np.linalg.norm(dd, axis=1).mean()      # mean over tips (one tip: |x - xd|)
        print(f'{label}: max V/V0 {np.max(d["V"] / d["V"][0]):.2f}, final error {1e3 * err:.1f} mm')
    print(f'wrote {OUT / name}.pdf/.png')


if __name__ == '__main__':
    main()
