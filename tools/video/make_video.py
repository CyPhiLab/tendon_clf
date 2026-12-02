"""Build the project video: simulation runs, rendered segments, and a final encode under a size cap.

Usage (from the repo root, conda env `nonlinear`):
    python tools/video/make_video.py all                  # sims (cached) + segments (cached) + both final encodes
    python tools/video/make_video.py all --version anonymous   # only the double-blind version
    python tools/video/make_video.py sims --jobs 2        # just the 15 simulation runs
    python tools/video/make_video.py render --only sim_helix
    python tools/video/make_video.py stills               # one PNG per segment in cache/stills/, for checking

All on-screen text lives in storyboard() below. A segment is re-rendered when its entry or any of the
video modules change (its cache file name carries a hash of both); simulation runs are cached until
--force. The movies are read from --movies (the lab's OneDrive folder by default), never copied here.
"""

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))  # spirob_zmq

import cards  # noqa: E402
import encode  # noqa: E402
import hardware  # noqa: E402
import render_sim  # noqa: E402
import sim_runs  # noqa: E402
import style  # noqa: E402
from style import FPS  # noqa: E402

DATA = Path.home() / ('Library/CloudStorage/OneDrive-SharedLibraries-CaseWesternReserveUniversity/'
                      'CyPhiLab - CyPhiLab Library/Data/ekf_results/ekf_results')
MOVIES = DATA / 'movies'
CAM = {k: f'CyPhiLab Tentacle Robot 0{k}.mp4' for k in (1, 2, 3)}
# The sequential set-point runs behind the paper's Fig. 4 (one folder per run). Without them the video
# falls back to complete runs in ekf_results/real, then to the committed figure image.
HW_DIR = DATA / 'sequential_set_point'

AUTHORS = 'Huy Pham, Zach J. Patterson'
LAB = 'CyPhi Lab, Mechanical and Aerospace Engineering, Case Western Reserve University'
REPO = 'github.com/CyPhiLab/tendon_clf'


def storyboard(anonymous=False):
    """The shot list with all on-screen text. The anonymous version drops names, lab and repository link."""
    if anonymous:
        title_text = ('Control Lyapunov Functions for\nUnderactuated Soft Robots', 'Anonymous submission', '')
        closing = dict(name='closing_anon', title='Python code and robot models',
                       lines=['will be released with the paper'])
    else:
        title_text = ('Control Lyapunov Functions for\nUnderactuated Soft Robots', AUTHORS, LAB)
        closing = dict(name='closing', title=REPO,
                       lines=['Python code and robot models', f'{AUTHORS}  ·  CyPhi Lab, CWRU'])
    return [
        dict(name='title_anon' if anonymous else 'title', kind='title', cam=2, duration=4.5, text=title_text),
        dict(name='intro', kind='intro', duration=12.0, speed=4.0, limits_at=5.0,
             text=dict(kicker='The problem', title='Most soft robots are underactuated',
                       joints={'tendon': '{nv} joints', 'helix': 'a continuum, modelled with {nv} joints',
                               'spirob_horz': '{nv} joints'},
                       limits=['Their inputs are limited too. Every real actuator has a bounded input, and most soft-robot',
                               'transmissions apply force in one direction only: a motor-driven tendon can pull but cannot push.'])),
        dict(name='method', kind='qp', duration=18.0, step=2.2, kicker='Method', title='Soft ID-CLF-QP',
             rows=[(r'$\min_{\ddot q,\,u,\,\delta}$', r'$w_1\|J\ddot q+\dot J\dot q-\mu_{ref}\|^2$',
                    'Task-space tracking objective', None, 0),
                   (None, r'$+\; w_2\|\ddot q\|^2 + w_3\|u\|^2 + \rho\,\delta^2$',
                    r'Regularization of accelerations, inputs and slack $\delta$', None, 0),
                   ('s.t.', r'$\dot V(u,\ddot q) \leq -\frac{1}{\varepsilon}V + \delta$',
                    r'CLF condition: exponential decrease of $V$',
                    r'$V = \eta^\top P_\varepsilon\,\eta + \frac{\beta}{2}\,\dot q^\top M\dot q$ (task-space error and kinetic energy)', 1),
                   (None, r'$\bar M_a T\ddot q + \bar h_a = u$', 'Inverse dynamics for the actuated subspace',
                    'Requires a change of coordinates', 2),
                   (None, r'$u_{\min} \leq u \leq u_{\max}$', 'Input bounds (e.g. tension only for tendons)',
                    None, 3)]),
        *[dict(name=f'sim_{robot}', kind='sim', robot=robot, label=label, speed=4.0,
               text=dict(subtitle='Set-point sequence, 10 s per set point',
                         dots="Green: converged (under 20 mm, changing less than 1 mm/s). Red: not converged"))
          for robot, label in sim_runs.ROBOTS],
        dict(name='summary', kind='summary', duration=6.5,
             title='Only Soft ID-CLF-QP converges at every set point',
             note='Set points converged out of 5 per robot, in the runs above.\nConverged: mean error under 20 mm, '
                  'changing less than 1 mm/s, over the last 2 s of the hold'),
        dict(name='hardware', kind='hardware', cam=1, speed=2.0,
             text=dict(kicker='Hardware', title='SpiRob: an EKF on Vicon markers, controller at 200 Hz',
                       data_note='Plots: mean ± std over 10 runs, not synced with the video',
                       caption='Mean steady-state error across the set points: 17.7 ± 6.0 mm (Vicon)')),
        dict(kind='closing', duration=4.5, **closing),
    ]


VERSIONS = {'named': False, 'anonymous': True}


def hw_runs(directory):
    """The run files under directory (plain or gzip JSON lines, one or two levels down), or None."""
    from spirob_zmq.logfile import find_logs
    runs = find_logs(directory, '*/*') + find_logs(directory) if Path(directory).is_dir() else []
    return [str(r) for r in runs] or None


def code_hash():
    h = hashlib.sha1()
    for f in sorted(HERE.glob('*.py')):
        if f.name != 'make_video.py':
            h.update(f.read_bytes())
    return h.hexdigest()[:8]


def seg_path(cache, index, entry):
    key = hashlib.sha1((json.dumps(entry, sort_keys=True, default=str) + code_hash()).encode())
    return Path(cache) / 'segments' / f"{index:02d}_{entry['name']}_{key.hexdigest()[:10]}.mp4"


def frames_for(entry, args):
    """(frame iterator, frame count) for a storyboard entry."""
    kind, cache = entry['kind'], args.cache
    if kind == 'title':
        return hardware.title_frames(args.movies / CAM[entry['cam']], entry['text'], entry['duration'])
    if kind == 'intro':
        return render_sim.intro_frames(cache, entry['text'], entry['speed'], entry['duration'], entry['limits_at'])
    if kind == 'qp':
        states = cards.qp_states(entry['kicker'], entry['title'], entry['rows'])
        times = [0.0] + [0.6 + (i - 1) * entry['step'] for i in range(1, len(states))]  # then hold the full slide
        n = int(entry['duration'] * FPS)
        return style.fade(style.build(states, times, entry['duration']), n), n
    if kind == 'sim':
        return render_sim.sim_frames(cache, entry['robot'], entry['label'], entry['text'], speed=entry['speed'])
    if kind == 'summary':
        robots = [label for _, label in sim_runs.ROBOTS]
        rows = []
        for control, cname in sim_runs.CONTROLLERS:
            cells = [f"{sum(ok for _, ok in sim_runs.hold_status(sim_runs.load_run(cache, r, control), r))}/5"
                     for r, _ in sim_runs.ROBOTS]
            rows.append((cname, style.CONTROL_COLORS[control], cells, control == 'id_clf_qp'))
        n = int(entry['duration'] * FPS)
        frame = cards.summary_state(entry['title'], robots, rows, entry['note'])
        return style.fade(style.hold(frame, entry['duration']), n), n
    if kind == 'hardware':
        data = hardware.hw_data(cache, hw_runs(args.hw_dir), jobs=args.jobs)
        return hardware.hardware_frames(args.movies / CAM[entry['cam']], data, entry['text'], speed=entry['speed'])
    if kind == 'closing':
        n = int(entry['duration'] * FPS)
        frame = cards.plain_state(None, entry['title'], entry['lines'])
        return style.fade(style.hold(frame, entry['duration']), n, 0.5, 0.8), n
    raise ValueError(kind)


def render(args, board):
    paths = []
    for index, entry in enumerate(board):
        path = seg_path(args.cache, index, entry)
        paths.append(path)
        if args.only and entry['name'] not in args.only or path.exists():
            continue
        for old in path.parent.glob(f"{index:02d}_{entry['name']}_*.mp4"):
            old.unlink()
        frames, n = frames_for(entry, args)
        print(f"[render] {entry['name']}: {n / FPS:.1f} s", flush=True)
        written = encode.write_segment(path, frames)
        path.with_suffix('.json').write_text(json.dumps({'frames': written}))
    return paths


def stills(args, board):
    from PIL import Image
    out = Path(args.cache) / 'stills'
    out.mkdir(parents=True, exist_ok=True)
    for index, entry in enumerate(board):
        if args.only and entry['name'] not in args.only:
            continue
        frames, n = frames_for(entry, args)
        frame = next(itertools.islice(frames, int(n * args.at), None))
        Image.fromarray(frame).save(out / f"{index:02d}_{entry['name']}.png")
        print(f"[stills] {entry['name']}", flush=True)


def assemble(args, paths, out, work):
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f'missing segments (run the render stage): {[p.name for p in missing]}')
    frames = sum(json.loads(p.with_suffix('.json').read_text())['frames'] for p in paths)
    encode.final_encode(paths, frames / FPS, out, work, args.target_mb, args.max_mb)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['sims', 'render', 'stills', 'assemble', 'all'])
    ap.add_argument('--movies', type=Path, default=MOVIES)
    ap.add_argument('--hw-dir', type=Path, default=HW_DIR, help='sequential set-point hardware runs (paper Fig. 4)')
    ap.add_argument('--cache', type=Path, default=HERE / 'cache')
    ap.add_argument('--out', type=Path, default=HERE / 'out' / 'clf_soft_robots.mp4')
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--force', action='store_true', help='redo the simulation runs')
    ap.add_argument('--only', nargs='*', help='segment names to render or still (default: all)')
    ap.add_argument('--target-mb', type=float, default=40.0)
    ap.add_argument('--max-mb', type=float, default=50.0)
    ap.add_argument('--version', choices=['both', *VERSIONS], default='both',
                    help='named, anonymous (for double-blind review; written next to --out with an _anonymous suffix), or both')
    ap.add_argument('--at', type=float, default=0.6, help='stills: fraction of each segment to grab')
    args = ap.parse_args()
    if args.stage in ('sims', 'all'):
        sim_runs.run_all(args.cache, args.jobs, args.force)
    for version in VERSIONS if args.version == 'both' else [args.version]:
        board = storyboard(VERSIONS[version])
        out = args.out if version == 'named' else args.out.with_name(f'{args.out.stem}_anonymous{args.out.suffix}')
        if args.stage == 'stills':
            stills(args, board)
        if args.stage in ('render', 'all'):
            render(args, board)
        if args.stage in ('assemble', 'all'):
            paths = [seg_path(args.cache, i, e) for i, e in enumerate(board)]
            assemble(args, paths, out, Path(args.cache) / f'final_{version}')

if __name__ == '__main__':
    main()
