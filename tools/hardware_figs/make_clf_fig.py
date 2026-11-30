"""Hardware version of the CLF convergence figure: V/V(0) and task position vs target.

Usage: python tools/hardware_figs/make_clf_fig.py [run.jsonl ...] [--beta B] [--e E] [--name NAME]

With no runs given, uses every complete run in ekf_results/real (all five targets, no fault).
With several runs, each panel shows the mean (line) and +/- 1 std (band) across runs, after
resampling every run onto a common 100 Hz grid. One run is plotted as is.

V is recomputed offline from the logged EKF state, with the same CLF as control_node:
    V = eta' Pe eta + beta/2 dq' M(q) dq,   eta = [x - x_d; xdot - xdot_d]
Pe uses the control_node construction from e and task_dim = 3. beta and e default to the
spirob_horz profile; pass the values the run used if they differed.
Time zero is the first motor command (controller start), so target switches fall at 10, 20, ... s.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy import linalg

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from spirob_zmq.robots import ROBOTS  # noqa: E402

PROFILE = ROBOTS['spirob_horz']
REAL_DIR = ROOT / 'ekf_results' / 'real'
OUT = Path(__file__).with_name('figures')

INK, INK2, GRID = '#1a1a1a', '#555555', '#e6e6e6'
XYZ = ['#2a78d6', '#eb6834', '#1baf7a']          # x, y, z (matches the sim figure)
# Background of each target hold: pale, and away from the x/y/z line hues
HOLD_COLORS = ['#e4ecf6', '#e6f1e6', '#f9efdc', '#f5e3e7', '#ebe6f3']   # slate, sage, sand, rose, lilac
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'STIXGeneral'],
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Times New Roman', 'mathtext.it': 'Times New Roman:italic',
    'mathtext.bf': 'Times New Roman:bold', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
    'lines.linewidth': 1.0, 'savefig.dpi': 300, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})


def load(path):
    tgt, vic, est, spd, cmd_t, fault = [], [], [], [], None, None
    with open(path) as f:
        for line in f:
            if '"/spirob/motor_state"' in line[:80]:
                continue
            rec = json.loads(line)
            topic, m = rec['topic'], rec['msg']
            if topic == '/spirob/target_state':
                tgt.append([m['stamp'], *m['position_m']])
            elif topic == '/spirob/tracking_state':
                if m['source'] == 'vicon' and m.get('is_valid', True):
                    vic.append([m['stamp'], *m['position_m']])
            elif topic == '/spirob/robot_state':
                if m.get('is_valid', True):
                    est.append((m['stamp'], m['q'], m['dq'], m['task_pos'], m['task_vel']))
            elif topic == '/spirob/velocity_feedback':
                if 'measured_speed_rad_s' in m:
                    spd.append([m['stamp'], *m['measured_speed_rad_s']])
            elif topic == '/spirob/motor_command' and cmd_t is None:
                cmd_t = m['stamp']
            elif 'fault' in m:
                fault = m['fault']
    if cmd_t is None:
        raise ValueError(f'{path.name}: no motor commands (controller never started)')
    a = lambda x: np.asarray(x, float)
    return dict(
        name=path.name, fault=fault, t0=cmd_t, tgt=a(tgt), vic=a(vic), spd=a(spd),
        est_t=a([e[0] for e in est]), q=a([e[1] for e in est]), dq=a([e[2] for e in est]),
        task_pos=a([e[3] for e in est]), task_vel=a([e[4] for e in est]))


def clf_values(run, beta, e):
    m = 3
    F = np.zeros((2 * m, 2 * m)); F[:m, m:] = np.eye(m)
    G = np.zeros((2 * m, m)); G[m:, :] = np.eye(m)
    scale = linalg.block_diag(np.eye(m) / e, np.eye(m))
    Pe = scale.T @ linalg.solve_continuous_are(F, G, np.eye(2 * m), np.eye(m)) @ scale

    model = mujoco.MjModel.from_xml_path(PROFILE['model_path'])
    data = mujoco.MjData(model)
    M = np.zeros((model.nv, model.nv))
    nq = run['q'].shape[1]
    # target held by the controller at each EKF sample (setpoints: zero reference velocity)
    idx = np.clip(np.searchsorted(run['tgt'][:, 0], run['est_t'], side='right') - 1, 0, None)
    target = run['tgt'][idx, 1:]
    # The EKF's task_pos/task_vel are for the 'ee' site; the controller tracks site_name
    site = model.site(PROFILE['site_name']).id
    jac = np.zeros((3, model.nv))
    V = np.empty(len(run['est_t']))
    for k in range(len(V)):
        data.qpos[:nq] = run['q'][k]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_crb(model, data)
        mujoco.mj_fullM(model, data, M)
        mujoco.mj_jacSite(model, data, jac, None, site)
        dq = run['dq'][k]
        eta = np.concatenate((data.site_xpos[site] - target[k], jac[:, :nq] @ dq))
        V[k] = eta @ Pe @ eta + beta * 0.5 * dq @ M[:nq, :nq] @ dq
    return V




def process(path, beta, e, dt=0.01):
    """One run on a common grid starting at the controller start: V/V0, tip xyz, normalized speeds."""
    run = load(path)
    t0 = run['t0']
    V = clf_values(run, beta, e)
    t_est = run['est_t'] - t0
    t_vic = run['vic'][:, 0] - t0
    t_spd = run['spd'][:, 0] - t0
    t_tgt = run['tgt'][:, 0] - t0
    t_end = min(t_est[-1], t_vic[-1], t_spd[-1], t_tgt[-1])
    grid = np.arange(0.0, t_end, dt)
    interp = lambda t, y: np.column_stack([np.interp(grid, t, y[:, i]) for i in range(y.shape[1])])
    V0 = np.interp(0.0, t_est, V)
    spd = run['spd'][:, 1:]
    # targets are piecewise constant: hold the last one instead of interpolating across a switch
    held = np.clip(np.searchsorted(t_tgt, grid, side='right') - 1, 0, None)
    return dict(name=run['name'], fault=run['fault'], grid=grid,
                V=np.interp(grid, t_est, V) / V0, tip=interp(t_vic, run['vic'][:, 1:]),
                target=run['tgt'][held, 1:], spd=interp(t_spd, spd) / np.max(np.abs(spd)))


def complete_runs():
    runs = []
    for path in sorted(REAL_DIR.glob('*.jsonl')):
        n_targets, fault = 0, False
        last = None
        with open(path) as f:
            for line in f:
                if '"/spirob/target_state"' in line[:80]:
                    pos = tuple(json.loads(line)['msg']['position_m'])
                    n_targets += pos != last
                    last = pos
                elif '"fault"' in line:
                    fault = True
        if n_targets >= 5 and not fault:
            runs.append(path)
    return runs


def label_holds(edges, hold_targets):
    """(label, color, start, end) per hold; a target seen before keeps its first label and color."""
    names, holds = [], []
    for a, b, x in zip(edges[:-1], edges[1:], hold_targets):
        k = next((i for i, y in enumerate(names) if np.allclose(x, y, atol=1e-6)), None)
        if k is None:
            names.append(np.asarray(x))
            k = len(names) - 1
        holds.append((f'P{k + 1}', HOLD_COLORS[k % len(HOLD_COLORS)], a, b))
    return holds


def hold_legend(fig, holds, y):
    unique = list(dict.fromkeys((label, color) for label, color, _, _ in holds))
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=color, ec=INK2, lw=0.4) for _, color in unique],
               [label for label, _ in unique], ncol=len(unique), loc='lower center',
               bbox_to_anchor=(0.5, y), frameon=False, handlelength=1.4, columnspacing=1.2)


def band(ax, t, Y, color, label=None, lw=1.0, ls='-'):
    mean = np.nanmean(Y, axis=0)
    if len(Y) > 1:
        std = np.nanstd(Y, axis=0, ddof=1)
        ax.fill_between(t, mean - std, mean + std, color=color, alpha=0.22, lw=0)
    ax.plot(t, mean, color=color, lw=lw, ls=ls, label=label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='*', type=Path)
    ap.add_argument('--beta', type=float, default=PROFILE['beta'])
    ap.add_argument('--e', type=float, default=PROFILE['e'])
    ap.add_argument('--name', default=None)
    args = ap.parse_args()
    paths = args.runs or complete_runs()
    if not paths:
        raise SystemExit('no runs')
    name = args.name or ('fig_hw_clf' if len(paths) == 1 else 'fig_hw_clf_mean')

    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor() as ex:
        runs = list(ex.map(process, paths, [args.beta] * len(paths), [args.e] * len(paths)))
    # Runs end at slightly different times: pad with NaN and keep the span most runs cover
    longest = max(runs, key=lambda r: len(r['grid']))['grid']
    count = np.zeros(len(longest), int)
    for r in runs:
        count[:len(r['grid'])] += 1
    n = int(np.nonzero(count >= max(2, (len(runs) + 1) // 2))[0][-1]) + 1 if len(runs) > 1 else len(longest)
    t = longest[:n]

    def stack(key):
        out = np.full((len(runs), n) + runs[0][key].shape[1:], np.nan)
        for k, r in enumerate(runs):
            m = min(n, len(r[key]))
            out[k, :m] = r[key][:m]
        return out
    V, tip, target = stack('V'), stack('tip'), stack('target')
    # Switch times jitter by a sample or two between runs; flag only a genuinely different sequence
    mismatch = np.mean(np.any(np.abs(target - target[0]) > 1e-6, axis=2))
    if mismatch > 0.01:
        print(f'warning: targets differ between runs on {100 * mismatch:.1f}% of samples')
    target = np.nanmedian(target, axis=0)
    if count[n - 1] < len(runs):
        print(f'{len(runs) - count[n - 1]} of {len(runs)} runs end before t = {t[-1]:.1f} s')
    jumps = np.any(np.abs(np.diff(target, axis=0)) > 1e-9, axis=1)
    switches = t[1:][jumps]
    switches = switches[np.r_[True, np.diff(switches) > 0.1]] if len(switches) else switches

    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.1), sharex=True,
                             gridspec_kw={'height_ratios': [1, 1.3]})
    ax_v, ax_x = axes

    band(ax_v, t, V, XYZ[2])
    ax_v.set_ylabel(r'$V(t)/V(0)$')
    ax_v.set_ylim(0, 1.05)

    # Task position: Vicon tip per axis (solid, mean +/- std) against the target (dashed)
    for i, c in enumerate('xyz'):
        band(ax_x, t, tip[:, :, i], XYZ[i], label=f'{c} actual')
        ax_x.plot(t, target[:, i], '--', color=XYZ[i], lw=0.9)
    ax_x.set_ylabel('Task Position (m)')
    handles, labels = ax_x.get_legend_handles_labels()
    ax_x.legend(handles + [plt.Line2D([], [], ls='--', color=INK2)], labels + ['target'], ncol=4,
                loc='upper center', bbox_to_anchor=(0.5, 1.0), frameon=True, framealpha=0.9,
                handlelength=1.6, columnspacing=0.8)
    ax_x.set_xlabel('Time (s)')

    # One shaded column per target hold, P1..Pn, kept pale so the traces stay readable
    edges = np.r_[0.0, switches, t[-1]]
    holds = label_holds(edges, target[np.searchsorted(t, edges[:-1] + 0.05)])
    for ax, tag in zip(axes, '(a) (b)'.split()):
        for _, color, a, b in holds:
            ax.axvspan(a, b, color=color, lw=0, zorder=0)
        for s in switches:
            ax.axvline(s, color=INK2, ls='--', lw=0.7, zorder=0.5)
        ax.text(0.985, 0.93, tag, transform=ax.transAxes, ha='right', va='top', fontsize=9, color=INK,
                bbox=dict(fc='white', ec='none', pad=0.5, alpha=0.85))
    ax_x.set_xlim(0, t[-1])

    fig.align_ylabels(axes)
    fig.tight_layout(h_pad=0.4)
    hold_legend(fig, holds, 0.965)
    OUT.mkdir(exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{ext}', bbox_inches='tight', pad_inches=0.02)
    last = np.array([np.nonzero(~np.isnan(tip[k, :, 0]))[0][-1] for k in range(len(runs))])
    err = np.linalg.norm(tip[np.arange(len(runs)), last] - target[last], axis=1)
    print(f'{len(runs)} runs: {", ".join(r["name"] for r in runs)}')
    print(f'beta={args.beta} e={args.e}; final Vicon error {1e3 * err.mean():.1f} +/- '
          f'{1e3 * err.std(ddof=1) if len(err) > 1 else 0:.1f} mm; wrote {OUT / name}.pdf/.png')


if __name__ == '__main__':
    main()
