"""Launch the broker and nodes. -p key=value for all nodes, -p node.key=value for one."""

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from spirob_zmq.core import REPO_ROOT
from spirob_zmq.logfile import SUFFIX, run_name

LAUNCHES = {
    'ekf': ['virtual_measurement_node', 'state_estimation_node', 'control_node',
            'simulation_node', 'hardware_node'],
    'real_ekf': ['real_measurement_node', 'state_estimation_node', 'control_node',
                 'simulation_node', 'hardware_node'],
    'no_ekf': ['get_state_node', 'control_node', 'simulation_node'],
    'teleop': ['get_state_node', 'teleop_node', 'simulation_node'],
    'real_teleop': ['teleop_node', 'hardware_node'],
    # Teleop with the left stick of a game controller (teleop_node input=gamepad)
    'gamepad': ['get_state_node', 'teleop_node', 'simulation_node'],
    'real_gamepad': ['teleop_node', 'hardware_node'],
    # Scripted open-loop currents with markers recorded, for checking and fitting the model (replay_hw)
    'sysid': ['virtual_measurement_node', 'current_profile_node', 'hardware_node'],
    'real_sysid': ['real_measurement_node', 'current_profile_node', 'hardware_node'],
    'mechanics_sysid': ['virtual_measurement_node', 'current_profile_node', 'hardware_node'],
    'real_mechanics_sysid': ['real_measurement_node', 'current_profile_node', 'hardware_node'],
}
VIEWER_NODES = {'simulation_node'}
# Per-mode node defaults, applied before --config and -p so those still override them
# The sysid tests pay tendon out with positive current: open the model's control range for them
SYSID_RANGE = 'actuator_ctrlrange=[-1.9,0.55]'
GAMEPAD = 'input="gamepad"'
MODE_PARAMS = {'real_teleop': {'hardware_node': ['dry_run=false']},
               # The viewer looks down the robot from behind the base, as the stick directions are defined
               'gamepad': {'teleop_node': [GAMEPAD], 'simulation_node': [
                   'viewer_azimuth=90', 'viewer_elevation=-15', 'viewer_pan_right=0']},
               'real_gamepad': {'teleop_node': [GAMEPAD], 'hardware_node': ['dry_run=false']},
               'sysid': {'hardware_node': [SYSID_RANGE], 'virtual_measurement_node': [SYSID_RANGE]},
               'real_sysid': {'hardware_node': ['dry_run=false', SYSID_RANGE]},
               'mechanics_sysid': {'current_profile_node': ['tests=["mechanics"]']},
               'real_mechanics_sysid': {'current_profile_node': ['tests=["mechanics"]'],
                                         'hardware_node': ['dry_run=false']}}
# Where each mode's recordings and plots go
RESULTS_DIR = REPO_ROOT / 'ekf_results'
RESULTS_SUBDIR = {'ekf': 'sim', 'no_ekf': 'sim', 'teleop': 'sim', 'gamepad': 'sim', 'sysid': 'sim',
                  'real_ekf': 'real', 'real_teleop': 'real', 'real_gamepad': 'real', 'real_sysid': 'real'}
# Post-run report: the model replay for the open-loop sysid runs, the estimator report otherwise
REPORT = {'sysid': 'spirob_zmq.replay_hw', 'real_sysid': 'spirob_zmq.replay_hw',
              'mechanics_sysid': 'spirob_zmq.replay_hw', 'real_mechanics_sysid': 'spirob_zmq.replay_hw'}


def _viewer_python():
    if sys.platform != 'darwin':
        return sys.executable
    candidate = Path(sys.executable).with_name('mjpython')
    if candidate.exists():
        return str(candidate)
    found = shutil.which('mjpython')
    if found:
        return found
    sys.exit('macOS: the MuJoCo viewer needs `mjpython` (ships with `pip install mujoco`), '
             'but it was not found. Install mujoco in this environment or use --headless.')


def _split_params(items):
    shared, per_node = [], {}
    for item in items:
        key, sep, _ = item.partition('=')
        if not sep:
            sys.exit(f'-p expects KEY=VALUE, got {item!r}')
        node, dot, _ = key.partition('.')
        if dot and node.endswith('_node'):
            per_node.setdefault(node, []).append(item[len(node) + 1:])
        else:
            shared.append(item)
    return shared, per_node


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=sorted(LAUNCHES), default='ekf')
    parser.add_argument('--tracking', choices=['setpoint', 'trajectory', 'four_point', 'polygon',
                                               'polygon_sequence'], default=None,
                        help='controller reference type (default: setpoint)')
    parser.add_argument('--omega', type=float, default=None,
                        help='trajectory phase speed in rad/s (default: 1.0)')
    parser.add_argument('--speed', type=float, default=None,
                        help='polygon edge speed in m/s (default: 0.005, must be positive)')
    parser.add_argument('--headless', action='store_true', help='do not start the MuJoCo viewer')
    parser.add_argument('--duration', type=float, default=None, help='stop after this many seconds')
    parser.add_argument('--no-broker', action='store_true', help='a broker is already running')
    parser.add_argument('-p', '--param', action='append', default=[], metavar='[NODE.]KEY=VALUE')
    parser.add_argument('--config', help='JSON file: {"key": v, "node_name": {"key": v}}')
    parser.add_argument('--no-record', action='store_true', help='do not record topics or plot')
    parser.add_argument('--name', help='run name (default: timestamp)')
    args = parser.parse_args(argv)
    if (args.tracking is not None or args.omega is not None or args.speed is not None
            ) and 'control_node' not in LAUNCHES[args.mode]:
        parser.error('--tracking, --omega and --speed require a mode with control_node')
    if args.omega is not None and not math.isfinite(args.omega):
        parser.error('--omega must be finite')
    if args.speed is not None and (not math.isfinite(args.speed) or args.speed <= 0):
        parser.error('--speed must be finite and positive')
    shared, per_node = _split_params(args.param)
    config = {}
    if args.config:
        with open(args.config) as f:
            config = json.load(f)

    node_args = {}
    for name in LAUNCHES[args.mode]:
        cmd = []
        for item in MODE_PARAMS.get(args.mode, {}).get(name, []):
            cmd += ['-p', item]
        node_cfg = {k: v for k, v in config.items() if not isinstance(v, dict)}
        node_cfg.update(config.get(name, {}))
        if name == 'control_node' and not args.headless:
            cmd += ['-p', 'start_delay_s=2.0']
        for key, value in node_cfg.items():
            cmd += ['-p', f'{key}={json.dumps(value)}']
        for item in shared + per_node.get(name, []):
            cmd += ['-p', item]
        if name == 'control_node':
            if args.tracking is not None:
                cmd += ['-p', f'tracking={args.tracking}']
            if args.omega is not None:
                cmd += ['-p', f'omega={args.omega}']
            if args.speed is not None:
                cmd += ['-p', f'speed={args.speed}']
        node_args[name] = cmd

    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [str(REPO_ROOT), env.get('PYTHONPATH')]))
    env.setdefault('PYTHONUNBUFFERED', '1')

    procs = []
    popen_kw = {'cwd': str(REPO_ROOT), 'env': env}
    if sys.platform == 'win32':
        popen_kw['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP

    def spawn(name, cmd):
        print(f'[launch] starting {name}: {" ".join(cmd)}', flush=True)
        procs.append((name, subprocess.Popen(cmd, **popen_kw)))

    if not args.no_broker:
        spawn('broker', [sys.executable, '-m', 'spirob_zmq.broker'])
        time.sleep(0.2)

    record_path = None
    if not args.no_record:
        out_dir = RESULTS_DIR / RESULTS_SUBDIR[args.mode]
        out_dir.mkdir(parents=True, exist_ok=True)
        record_path = out_dir / f'{args.name or time.strftime("%Y%m%d_%H%M%S")}{SUFFIX}'
        spawn('recorder', [sys.executable, '-m', 'spirob_zmq.topic', 'record', str(record_path)])
        time.sleep(0.2)  # subscribe before nodes start publishing

    for name in LAUNCHES[args.mode]:
        if name in VIEWER_NODES and args.headless:
            continue
        python = _viewer_python() if name in VIEWER_NODES else sys.executable
        cmd = [python, '-m', f'spirob_zmq.nodes.{name}']
        spawn(name, cmd + node_args[name])

    deadline = None if args.duration is None else time.monotonic() + args.duration
    exit_code = 0
    try:
        while True:
            for name, proc in procs:
                code = proc.poll()
                if code is not None:
                    print(f'[launch] {name} exited with code {code}; shutting down', flush=True)
                    exit_code = code
                    raise StopIteration
            if deadline is not None and time.monotonic() > deadline:
                print('[launch] duration reached; shutting down', flush=True)
                raise StopIteration
            time.sleep(0.1)
    except (KeyboardInterrupt, StopIteration):
        pass
    finally:
        for name, proc in reversed(procs):
            if proc.poll() is None:
                if sys.platform == 'win32':
                    proc.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    proc.send_signal(signal.SIGINT)
        for name, proc in reversed(procs):
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()

    if record_path is not None and record_path.exists() and record_path.stat().st_size > 0:
        plot_path = record_path.with_name(f'{run_name(record_path)}.png')
        print(f'[launch] recorded {record_path}; plotting {plot_path}', flush=True)
        try:
            subprocess.run([sys.executable, '-m', REPORT.get(args.mode, 'spirob_zmq.ekf_report'),
                            str(record_path), '--plot', str(plot_path)], **popen_kw)
        except KeyboardInterrupt:
            pass
    return exit_code


if __name__ == '__main__':
    sys.exit(main())
