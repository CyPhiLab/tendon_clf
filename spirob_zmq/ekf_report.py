"""Score the estimator against ground truth from a recorded run."""

import argparse
import bisect
import csv
import json
from pathlib import Path

import numpy as np

from spirob_zmq.common import (EKF_DIAGNOSTICS, MOTOR_STATE, ROBOT_STATE, SITE_MEASUREMENT,
                               TRACKING_STATE, TRUE_STATE)


def load(path):
    est, truth, meas, motor = [], [], [], []
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            if rec['topic'] == ROBOT_STATE:
                est.append(rec)
            elif rec['topic'] == TRUE_STATE:
                truth.append(rec)
            elif rec['topic'] == SITE_MEASUREMENT:
                meas.append(rec)
            elif rec['topic'] == MOTOR_STATE:
                motor.append(rec)
    return est, truth, meas, motor


def motor_series(records):
    by_motor = {}
    for rec in records:
        msg = rec['msg']
        motor_id = msg.get('motor_id')
        if motor_id is None:
            continue
        series = by_motor.setdefault(motor_id, {'t': [], 'current': [], 'commanded_current': [], 'velocity': []})
        series['t'].append(rec['t'])
        series['velocity'].append(msg.get('velocity', float('nan')))
        series['current'].append(msg.get('current', float('nan')))
        series['commanded_current'].append(msg.get('commanded_current', msg.get('current', float('nan'))))
    return {
        motor_id: {key: np.asarray(values, dtype=float) for key, values in series.items()}
        for motor_id, series in by_motor.items()
    }


def pair(est, truth):
    truth_t = [r['t'] for r in truth]
    by_stamp = {round(r['msg']['stamp'], 6): r for r in truth}
    rows = []
    for r in est:
        if not r['msg']['is_valid']:
            continue
        tr = by_stamp.get(round(r['msg']['stamp'], 6))
        if tr is None:
            i = bisect.bisect_right(truth_t, r['t'] + 1e-9) - 1
            if i < 0:
                continue
            tr = truth[i]
        m, tr = r['msg'], tr['msg']
        ee_true = tr['ee_pos'] if 'ee_pos' in tr else tr['site_pos'][-3:]
        rows.append((r['t'], m['q'], m['dq'], m['task_pos'], tr['q'], tr['dq'], ee_true))
    cols = list(zip(*rows))
    return [np.asarray(c, dtype=float) for c in cols]


def summarize(path):
    est, truth, meas, motor = load(path)
    if not est or not truth:
        raise SystemExit(f'{path}: need both {ROBOT_STATE} and {TRUE_STATE} messages')
    t, q, dq, ee, q_t, dq_t, ee_t = pair(est, truth)
    ee_err = np.linalg.norm(ee - ee_t, axis=1)
    q_err = np.linalg.norm(q - q_t, axis=1)
    dq_err = np.linalg.norm(dq - dq_t, axis=1)
    duration = t[-1] - t[0] if len(t) > 1 else 0.0
    return {
        'n_est': len(t),
        'est_rate_hz': (len(t) - 1) / duration if duration > 0 else float('nan'),
        'ee_err_rms_mm': 1e3 * np.sqrt(np.mean(ee_err ** 2)),
        'ee_err_max_mm': 1e3 * ee_err.max(),
        'ee_err_final_mm': 1e3 * ee_err[-1],
        'q_err_rms_rad': np.sqrt(np.mean(q_err ** 2)),
        'dq_err_rms_rad_s': np.sqrt(np.mean(dq_err ** 2)),
        'ee_true_final': ee_t[-1].round(4).tolist(),
    }, {
        't0': min(t[0], motor[0]['t']) if motor else t[0],
        'errors': (t, ee_err, q_err, dq_err, ee, ee_t),
        'motor': motor_series(motor),
    }


def plot_hardware(runs, out):
    """Per motor: commanded vs feedback current, and feedback shaft velocity."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    motor_ids = sorted({mid for data in runs.values() for mid in data})
    if not motor_ids:
        raise SystemExit(f'no {MOTOR_STATE} messages to plot')
    nrows = 3 * len(motor_ids)
    fig, axes = plt.subplots(nrows, 1, figsize=(9, 2.2 * nrows), sharex=True, squeeze=False)
    axes = axes[:, 0]
    for path, data in runs.items():
        label = Path(path).stem
        t0 = min(m['t'][0] for m in data.values() if len(m['t']))
        for k, mid in enumerate(motor_ids):
            m = data.get(mid)
            if m is None or len(m['t']) == 0:
                continue
            ts = m['t'] - t0
            axes[3 * k].plot(ts, m['commanded_current'], label=f'{label} commanded')
            axes[3 * k + 1].plot(ts, m['current'], label=f'{label} feedback')
            axes[3 * k + 2].plot(ts, m['velocity'], label=f'{label} feedback')
    for k, mid in enumerate(motor_ids):
        axes[3 * k].set_ylabel(f'motor {mid}\ncommanded\ncurrent [A]')
        axes[3 * k + 1].set_ylabel(f'motor {mid}\nfeedback\ncurrent [A]')
        axes[3 * k + 2].set_ylabel(f'motor {mid}\nvelocity [rad/s]')
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel('time [s]')
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f'saved {out}')


def marker_series(meas, est):
    """Vicon, MuJoCo-predicted (EKF prior) and EKF-corrected marker positions, (T, n_markers, 3)."""
    def stack(records, key, valid=lambda m: True):
        rows = [(r['t'], r['msg'][key]) for r in records if key in r['msg'] and valid(r['msg'])]
        if not rows:
            return None, None
        t, data = zip(*rows)
        data = np.asarray(data, dtype=float)
        return np.asarray(t, dtype=float), data.reshape(len(t), -1, 3)
    is_valid = lambda m: m.get('is_valid', True)
    return {
        'Vicon': stack(meas, 'data'),
        'MuJoCo predicted': stack(est, 'site_pos_pred', valid=is_valid),
        'EKF corrected': stack(est, 'site_pos', valid=is_valid),
    }


def plot_markers(path, out):
    """One row per marker, one column per axis: Vicon vs MuJoCo prediction vs EKF corrected."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from spirob_zmq.robots import DEFAULT_ROBOT, ROBOTS

    est, _, meas, _ = load(path)
    series = marker_series(meas, est)
    t_m, p_m = series['Vicon']
    if p_m is None:
        print(f'{path}: no {SITE_MEASUREMENT} messages; skipping marker plot')
        return
    n = p_m.shape[1]
    series = {k: v for k, v in series.items() if v[1] is not None and v[1].shape[1] == n}
    names = ROBOTS[DEFAULT_ROBOT].get('site_names', [])
    names = names if len(names) == n else [f'marker {i}' for i in range(n)]
    t0 = min(t[0] for t, _ in series.values())

    # EKF corrected is drawn wide and underneath so MuJoCo predicted stays visible when they overlap
    styles = {'Vicon': dict(color='k', lw=0.8, alpha=0.6, zorder=3),
              'MuJoCo predicted': dict(color='tab:orange', lw=1.0, ls=':', zorder=4),
              'EKF corrected': dict(color='tab:blue', lw=2.5, alpha=0.5, zorder=2)}
    fig, axes = plt.subplots(n, 3, figsize=(13, 2.0 * n), sharex=True, squeeze=False)
    for i in range(n):
        for k, axis in enumerate('xyz'):
            ax = axes[i, k]
            for label, (t, p) in series.items():
                ax.plot(t - t0, 1e3 * p[:, i, k], label=label, **styles[label])
            ax.grid(True, alpha=0.3)
            if i == 0:
                ax.set_title(f'{axis} [mm]')
        axes[i, 0].set_ylabel(names[i], fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel('time [s]')
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f'saved {out}')


def marker_plot_path(plot):
    p = Path(plot)
    return p.with_name(f'{p.stem}_markers{p.suffix or ".png"}')


def load_tracking(path):
    with open(path) as f:
        return [rec for line in f if (rec := json.loads(line)).get('topic') == TRACKING_STATE]


def export_tracking_csv(path):
    records = load_tracking(path)
    if not records:
        print(f'{path}: no tracking-state messages; skipping tracking CSV')
        return
    out = Path(path).with_name(f'{Path(path).stem}_tracking.csv')
    t0 = min(r['msg']['stamp'] for r in records)
    with out.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'recorded_at_s', 'stamp_s', 'elapsed_s', 'site_name', 'source', 'frame', 'is_valid',
            'x_m', 'y_m', 'z_m', 'target_x_m', 'target_y_m', 'target_z_m',
            'error_x_m', 'error_y_m', 'error_z_m', 'error_norm_m',
        ])
        for r in records:
            m = r['msg']
            writer.writerow([
                r['t'], m['stamp'], m['stamp'] - t0, m['site_name'], m['source'],
                m['frame'], m['is_valid'], *m['position_m'], *m['target_m'],
                *m['error_m'], m['error_norm_m'],
            ])
    print(f'saved {out}')
    return out


def plot_tracking(path, out):
    """Error of the tracked site (control_node's site_name) to target_pos over time.

    Shows the Vicon-measured error when the site is a marker, plus the EKF-estimated error.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from spirob_zmq.robots import DEFAULT_ROBOT, ROBOTS

    profile = ROBOTS[DEFAULT_ROBOT]
    site = profile.get('site_name', 'ee')
    target = np.asarray(profile.get('target_pos', [np.nan] * 3), dtype=float)
    names = list(profile.get('site_names', []))

    est, _, meas, _ = load(path)
    series = marker_series(meas, est)
    curves = {}
    tracking = load_tracking(path)
    if not tracking and (target.shape != (3,) or not np.isfinite(target).all()):
        print(f'{path}: no recorded target or configured setpoint; skipping tracking plot')
        return
    if tracking:
        site = tracking[0]['msg']['site_name']
        target = np.asarray(tracking[0]['msg']['target_m'], dtype=float)
        labels = {'vicon': 'Vicon', 'estimated': 'EKF corrected',
                  'simulated': 'Simulated measurement', 'measured': 'Measured'}
        for source in dict.fromkeys(r['msg']['source'] for r in tracking):
            rows = [r['msg'] for r in tracking if r['msg']['source'] == source]
            curves[labels[source]] = (
                np.asarray([m['stamp'] for m in rows]),
                np.asarray([m['position_m'] for m in rows], dtype=float),
                np.asarray([m['target_m'] for m in rows], dtype=float),
            )
    elif site in names:
        i = names.index(site)
        for label in ('Vicon', 'EKF corrected'):
            t, p = series[label]
            if p is not None and p.shape[1] == len(names):
                curves[label] = (t, p[:, i, :], target)
    elif site == 'ee':
        rows = [(r['t'], r['msg']['task_pos']) for r in est if r['msg'].get('is_valid', True)]
        if rows:
            t, p = zip(*rows)
            curves['EKF corrected'] = (np.asarray(t, float), np.asarray(p, float), target)
    if not curves:
        print(f'{path}: no data for tracked site {site!r}; skipping tracking plot')
        return

    t0 = min(t[0] for t, _, _ in curves.values())
    styles = {'Vicon': dict(color='k', lw=0.8, alpha=0.7),
              'EKF corrected': dict(color='tab:blue', lw=1.2, ls='--')}
    fig, axes = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
    for label, (t, p, targets) in curves.items():
        valid = np.all(np.isfinite(p), axis=1)
        err = 1e3 * (p - targets)[valid]
        t = t[valid] - t0
        for k, axis in enumerate('xyz'):
            axes[k].plot(t, err[:, k], label=label, **styles.get(label, {}))
        axes[3].plot(t, np.linalg.norm(err, axis=1), label=label, **styles.get(label, {}))
        if len(err):
            print(f'  {label:14s} final |error| {np.linalg.norm(err[-1]):.1f} mm')
    for k, axis in enumerate('xyz'):
        axes[k].set_ylabel(f'{axis} error [mm]')
        axes[k].axhline(0.0, color='gray', lw=0.6)
    axes[3].set_ylabel('|error| [mm]')
    moving = any(np.asarray(targets).ndim == 2 and not np.allclose(targets, targets[0])
                 for _, _, targets in curves.values())
    axes[0].set_title(f'{site} - moving target' if moving
                      else f'{site} - target {np.round(target, 3).tolist()}')
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel('time [s]')
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f'saved {out}')


def load_diagnostics(path):
    with open(path) as f:
        return [rec for line in f if (rec := json.loads(line)).get('topic') == EKF_DIAGNOSTICS]


def summarize_diagnostics(path, records):
    if not records:
        print(f'  EKF diagnostics     none recorded')
        return
    messages = [r['msg'] for r in records]
    def peak(key):
        vals = [(float(m[key]), float(m['stamp'])) for m in messages
                if m.get(key) is not None and np.isfinite(m[key])]
        return max(vals) if vals else (float('nan'), float('nan'))

    first_bad = next((m for m in messages
                      if m.get('state_finite') is False or m.get('covariance_finite') is False
                      or m.get('predicted_state_finite') is False
                      or m.get('covariance_finite_after_prediction') is False
                      or m.get('event') == 'innovation_solve_failed'), None)
    rms, rms_t = peak('innovation_rms_m')
    dq, dq_t = peak('correction_dq_norm')
    pmax, pmax_t = peak('covariance_diag_max_after_prediction')
    if not np.isfinite(pmax):
        pmax, pmax_t = peak('covariance_diag_max')
    print(f'  EKF diagnostics     {len(messages)} updates')
    print(f'  max innovation RMS {1e3*rms:.3g} mm at {rms_t:.3f} s' if np.isfinite(rms)
          else '  max innovation RMS unavailable')
    print(f'  max dq correction  {dq:.3g} rad/s at {dq_t:.3f} s' if np.isfinite(dq)
          else '  max dq correction unavailable')
    print(f'  max covariance diag {pmax:.3g} at {pmax_t:.3f} s' if np.isfinite(pmax)
          else '  max covariance diag unavailable')
    if first_bad:
        print(f"  first non-finite   {first_bad.get('stamp', float('nan')):.3f} s; "
              f"event={first_bad.get('event', 'state/covariance became non-finite')}")
    else:
        print('  first non-finite   none')


def plot_diagnostics(records, out):
    """Compact time series of EKF innovations, corrections, covariance, and prediction health."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if not records:
        return
    messages = [r['msg'] for r in records]
    t0 = float(messages[0]['stamp'])
    t = np.asarray([float(m['stamp']) - t0 for m in messages])

    def values(key, scale=1.0):
        return np.asarray([np.nan if m.get(key) is None else float(m[key]) * scale for m in messages])

    def log10_values(key):
        v = values(key)
        valid = np.isfinite(v) & (v > 0)
        out = np.full(v.shape, np.nan)
        out[valid] = np.log10(v[valid])
        return out

    fig, axes = plt.subplots(5, 1, figsize=(10, 11), sharex=True)
    axes[0].plot(t, values('innovation_rms_m', 1e3), label='RMS')
    axes[0].plot(t, values('innovation_max_m', 1e3), label='max')
    axes[0].set_ylabel('innovation [mm]')
    axes[0].legend(fontsize=8)

    axes[1].plot(t, values('correction_q_norm'), label='q norm')
    axes[1].plot(t, values('correction_q_max_abs'), label='q max abs')
    axes[1].set_yscale('symlog', linthresh=1e-3)
    axes[1].set_ylabel('q correction [rad]')
    axes[1].legend(fontsize=8)

    axes[2].plot(t, values('correction_dq_norm'), label='dq norm')
    axes[2].plot(t, values('correction_dq_max_abs'), label='dq max abs')
    axes[2].set_yscale('symlog', linthresh=1e-3)
    axes[2].set_ylabel('dq correction [rad/s]')
    axes[2].legend(fontsize=8)

    p_before = log10_values('covariance_diag_max_before_prediction')
    p_after = log10_values('covariance_diag_max_after_prediction')
    if not np.isfinite(p_after).any():
        p_after = log10_values('covariance_diag_max')
    axes[3].plot(t, p_after, label='max diag P after predict/update')
    if np.isfinite(p_before).any():
        axes[3].plot(t, p_before, label='max diag P before predict')
    axes[3].set_ylabel('log10 max covariance diag')
    axes[3].legend(fontsize=8)

    f_norm = values('transition_jacobian_fro_norm')
    pred_dq = values('predicted_dq_max_abs')
    if np.isfinite(f_norm).any():
        f_line, = axes[4].plot(t, f_norm, color='tab:blue', label='transition Jacobian Frobenius norm')
    if np.isfinite(pred_dq).any():
        ax_right = axes[4].twinx()
        dq_line, = ax_right.plot(t, pred_dq, color='tab:orange', label='predicted max |dq| [rad/s]')
        ax_right.set_ylabel('predicted max |dq| [rad/s]')
    lines = ([f_line] if np.isfinite(f_norm).any() else [])
    if np.isfinite(pred_dq).any():
        lines.append(dq_line)
    if lines:
        axes[4].legend(lines, [line.get_label() for line in lines], fontsize=8, loc='upper left')
    axes[4].set_ylabel('Jacobian Frobenius norm')
    axes[4].set_xlabel('time [s]')

    bad = np.asarray([m.get('state_finite') is False or m.get('covariance_finite') is False
                      or m.get('predicted_state_finite') is False
                      or m.get('covariance_finite_after_prediction') is False for m in messages])
    if bad.any():
        for ax in axes:
            ax.axvline(t[bad][0], color='red', ls='--', lw=1, label='first non-finite')
    for ax in axes:
        ax.grid(True, which='both', alpha=0.3)
    fig.suptitle(Path(out).stem.replace('_diagnostics', '') + ' EKF diagnostics')
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f'saved {out}')


def extra_plots(runs, plot):
    """Marker and tracking figures, saved next to the main plot."""
    for path in runs:
        base = Path(plot) if len(runs) == 1 else Path(plot).with_name(f'{Path(path).stem}.png')
        plot_markers(path, marker_plot_path(base))
        plot_tracking(path, base.with_name(f'{base.stem}_tracking.png'))
        plot_diagnostics(load_diagnostics(path), base.with_name(f'{base.stem}_diagnostics.png'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--plot', help='save an error-vs-time figure to this path')
    args = parser.parse_args(argv)

    for path in args.runs:
        export_tracking_csv(path)

    # Hardware runs have no ground truth: plot motor feedback only
    loaded = {path: load(path) for path in args.runs}
    if not all(est and truth for est, truth, _, _ in loaded.values()):
        if not args.plot:
            raise SystemExit('no ground truth in recording; use --plot to plot motor feedback')
        plot_hardware({path: motor_series(motor) for path, (_, _, _, motor) in loaded.items()}, args.plot)
        extra_plots(args.runs, args.plot)
        return

    series = {}
    for path in args.runs:
        stats, series[path] = summarize(path)
        print(path)
        for k, v in stats.items():
            print(f'  {k:18s} {v:.4g}' if isinstance(v, float) else f'  {k:18s} {v}')
        summarize_diagnostics(path, load_diagnostics(path))

    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        motor_ids = sorted({motor_id for data in series.values() for motor_id in data['motor']})
        nrows = 3 + len(motor_ids)
        fig, axes = plt.subplots(nrows, 1, figsize=(9, max(8, 2.4 * nrows)), sharex=True)
        if nrows == 1:
            axes = [axes]
        run_labels = {path: Path(path).stem for path in series}
        for path, data in series.items():
            t0 = data['t0']
            t, ee_err, q_err, dq_err, *_ = data['errors']
            axes[0].plot(t - t[0], 1e3 * ee_err, label=path)
            axes[1].plot(t - t[0], q_err)
            axes[2].plot(t - t[0], dq_err)
            for row, motor_id in enumerate(motor_ids, start=3):
                motor = data['motor'].get(motor_id)
                if motor is None or len(motor['t']) == 0:
                    continue
                ts = motor['t'] - t0
                label = run_labels[path]
                axes[row].plot(ts, motor['current'], label=f'{label} feedback')
                axes[row].plot(ts, motor['commanded_current'], '--', label=f'{label} commanded')
        axes[0].set_ylabel('ee error [mm]')
        axes[1].set_ylabel('|q error| [rad]')
        axes[2].set_ylabel('|dq error| [rad/s]')
        for row, motor_id in enumerate(motor_ids, start=3):
            axes[row].set_ylabel(f'motor {motor_id}\ncurrent [A]')
            axes[row].grid(True, which='both', alpha=0.3)
            axes[row].legend(fontsize=8)
        axes[-1].set_xlabel('time [s]')
        for ax in axes[:3]:
            ax.set_yscale('log')
            ax.grid(True, which='both', alpha=0.3)
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=120)
        print(f'saved {args.plot}')
        extra_plots(args.runs, args.plot)


if __name__ == '__main__':
    main()
