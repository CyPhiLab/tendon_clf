#!/usr/bin/env python3
"""helix9 interactive demo: drag the red target sphere and watch the cable-driven helix follow it.

Robot: Robot('helix9') from robot.py: 3 modules x 3 pull-only Bowden cables (9 inputs, ctrl in [-1.9, 0], negative =
pull), 24 hinges + 12 compression slides, MuJoCo implicitfast at 1 kHz (mujoco_models/helix/helix_tendon_control.xml).
The controller runs every simulation step on fresh dynamics terms (mj_forward before each call).

Controllers (the repo's, in controllers/; pick with --controller, or switch live with the keypad keys 1-5):
  ic         impedance control: tensions for the commanded tip acceleration, clipped to the cable range   (keypad 1)
  uic        unified impedance control (UOSC)                                                         (keypad 2)
  icqp       IC-QP: inverse dynamics with the cable limits inside the QP                              (keypad 3)
  clfqp      CLF-QP                                                                                   (keypad 4)
  id-clf-qp  ours: ID-CLF-QP with helix9's settings in robot.py (default)                             (keypad 5)
Keypad 0 resets the robot to its settled start.

All controllers use Kp = 90, Kd = 2 sqrt(Kp) (robot.py's helix9 gains; --kp to change). The baselines use helix9's shared
weights, untuned for them. ID-CLF-QP on helix9 adds to the repo's weights a slack on the actuated rows (act_slack 300),
reg_u 0.2 and e 0.2 (see robot.py, the id_clf_qp block, and helix9/README.md).

Mouse: double-click the red sphere to select it, then hold Ctrl and drag with the RIGHT button to move it (Ctrl + left
drag rotates, which does nothing here). Space pauses. On macOS run it with `mjpython helix9/demo.py` instead of `python`.

Robot defaults (Robot.set_helix9_passives): hinge and compression springs x10 over the model file's (--bend-stiffness,
--axial-stiffness), hinge damping 0.1 N m s/rad and compression damping 20 N s/m (--hinge-damping, --slide-damping; the
model file's 1.0 and 60 are far overdamped). Plucked, this arm rings at ~1 Hz with a damping ratio of ~0.09. --original
runs the model file unchanged.

Headless check (no window): python helix9/demo.py --headless 8   runs every controller on a scripted target path and
prints the mean tracking error.

Logging: add --log to record every control tick (target, tip, state, applied tensions, actuator forces, and for
id-clf-qp the actuated-row slack, CLF slack, V, solve status and time) to one compressed .npz in helix9/logs/ (or --log
PATH). Controller switches and resets are marked in the file. Load it with  np.load(path)  (see README).

The robot hangs straight down at rest and is then fully extended (its slides only compress): targets below or level with
the resting tip but off to the side are out of reach.
"""
import argparse
import contextlib
import datetime
import io
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from controllers import (CLFQPController, CLFQPUController, IDCLFQPController, ImpedanceController,  # noqa: E402
                         ImpedanceQPController, UOSCController)
from robot import Robot  # noqa: E402

XML = REPO / 'mujoco_models' / 'helix' / 'helix_tendon_control.xml'
# name -> (controller class, Robot control_scheme: decides which of robot.py's weights apply, as in run.py)
CONTROLLERS = {
    'ic': (ImpedanceController, 'impedance'),
    'uic': (UOSCController, 'uosc'),
    'icqp': (ImpedanceQPController, 'impedance_QP'),
    'clfqp': (CLFQPController, 'clf_qp'),
    # CLF-QP solved over u (controllers/clf_qp_u.py): the paper's CLF-QP baseline here; over mu it is infeasible
    # at nearly every step with pull-only cables and applies zero input.
    'clfqp-u': (CLFQPUController, 'clf_qp'),
    'id-clf-qp': (IDCLFQPController, 'id_clf_qp'),
}
NAMES = tuple(CONTROLLERS)
SETTLE_S = 15.0
DEFAULT_ROBOT = dict(bend=10.0, axial=10.0, hinge_damping=0.1, slide_damping=20.0, settle=SETTLE_S)
ORIGINAL_ROBOT = dict(bend=1.0, axial=1.0, hinge_damping=None, slide_damping=None, settle=5.0)


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


class Helix:
    """One simulated helix9 shared by a Robot per controller (each with its control scheme's weights)."""

    def __init__(self, robot=None, kp=None):
        robot = dict(DEFAULT_ROBOT, **(robot or {}))
        self.robots = {}
        for name, (_, scheme) in CONTROLLERS.items():
            r = _quiet(Robot, 'helix9', scheme, model_path=XML)
            if not self.robots:
                r.set_helix9_passives(robot['bend'], robot['axial'], robot['hinge_damping'], robot['slide_damping'])
                self.m, self.d = r.model, r.data
            else:
                r.model, r.data = self.m, self.d          # one plant: the other Robots read the same model/data
            if kp is not None:
                r.Kp, r.Kd = float(kp), 2.0 * np.sqrt(kp)
            self.robots[name] = r
        self.controllers = {name: cls() for name, (cls, _) in CONTROLLERS.items()}
        self.settle_s = robot['settle']
        self.site = self.m.site('ee').id
        self.mocap = self.m.body('target').mocapid[0]
        self.lb = self.m.actuator_ctrlrange[:, 0].copy()
        self.ub = self.m.actuator_ctrlrange[:, 1].copy()
        self.kp = self.robots['id-clf-qp'].Kp
        self.kd = self.robots['id-clf-qp'].Kd
        self.dt = self.m.opt.timestep
        self.fails = 0
        self.info = {}      # diagnostics of the last control() call (read by RunLog)
        self._prev, self._last = None, None

    # ---- state -------------------------------------------------------------------------------------------------------
    def settle(self):
        """Zero tension for settle_s seconds (the start of every run), then put the target on the tip."""
        mujoco.mj_resetData(self.m, self.d)
        self.d.ctrl[:] = 0.0
        for _ in range(round(self.settle_s / self.dt)):
            mujoco.mj_step(self.m, self.d)
        self.d.qvel[:] = 0.0
        self.d.time = 0.0
        mujoco.mj_forward(self.m, self.d)
        self.d.mocap_pos[self.mocap] = self.d.site_xpos[self.site]
        self.start_tip = self.d.site_xpos[self.site].copy()
        self._prev, self._last = None, None

    def tip(self):
        return self.d.site_xpos[self.site].copy()

    def target(self):
        return self.d.mocap_pos[self.mocap].copy()

    def jac(self):
        jp = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jp, None, self.site)
        return jp

    # ---- control -----------------------------------------------------------------------------------------------------
    def control(self, name):
        """Run controller `name` once (it writes data.ctrl) at a set point: target velocity and acceleration 0."""
        if name != self._last:                              # no warm start across a switch
            self._prev, self._last = None, name
        mujoco.mj_forward(self.m, self.d)
        twist = self.target() - self.tip()
        zero = np.zeros(3)
        t0 = time.perf_counter()
        res = _quiet(self.controllers[name], self.robots[name], zero, zero, twist, self._prev)
        self.info = {'solve_ms': 1e3 * (time.perf_counter() - t0)}
        if name == 'id-clf-qp':
            sol = res.previous_solution
            if sol is self._prev:                           # the repo controller keeps the old cache on failure
                self.fails += 1
                self.info.update(qp_ok=False, fallback=True)
            else:
                self.info.update(V=res.lyapunov_value, clf_slack=float(sol['dl'][0]))
                if len(sol.get('s', ())):
                    self.info['act_slack'] = sol['s'].copy()
        self._prev = res.previous_solution
        return self.d.ctrl.copy()

    def step(self, name):
        u = self.control(name)
        mujoco.mj_step(self.m, self.d)
        return u


class RunLog:
    """Per-tick recorder. Call record(hx, name) right after each hx.step(name); save() writes one compressed .npz with
    the columns below plus 'meta' (a JSON string: settings, controller names, events)."""

    def __init__(self, path, hx, robot, argv):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        nu, nv = hx.m.nu, hx.m.nv
        f64, f32, i32, b = np.float64, np.float32, np.int32, np.bool_
        self.spec = dict(t=((), f64), wall=((), f64), ctrl=((), i32), segment=((), i32), target=((3,), f64),
                         tip=((3,), f32), tip_vel=((3,), f32), q=((nv,), f32), qd=((nv,), f32), u=((nu,), f32),
                         act_force=((nu,), f32), act_slack=((nu,), f32), clf_slack=((), f32), V=((), f32),
                         qp_ok=((), b), fallback=((), b), solve_ms=((), f32))
        self.n, self.cap = 0, 60000
        self.buf = {k: np.zeros((self.cap,) + sh, dt) for k, (sh, dt) in self.spec.items()}
        self.segment, self.events = 0, []
        r = hx.robots['id-clf-qp']
        ours = dict(reg_task_acc=r.reg_task_acc, reg_qdd=r.reg_qdd, reg_u=r.reg_u, reg_dl=r.reg_dl, beta=r.beta,
                    e=r.e, act_slack=r.act_slack)
        self.meta = dict(created=datetime.datetime.now().isoformat(timespec='seconds'), argv=argv,
                         controllers=list(NAMES), kp=hx.kp, kd=hx.kd, dt=hx.dt, robot=robot, id_clf_qp=ours,
                         nu=nu, nv=nv, ctrl_range=[hx.lb.tolist(), hx.ub.tolist()],
                         columns=dict(
                             t='sim time, s', wall='wall clock, s since start', ctrl='index into controllers',
                             segment='increments on every reset', target='target tip position, m',
                             tip='tip position, m', tip_vel='J qdot, m/s', q='joint positions', qd='joint velocities',
                             u='applied ctrl (negative = pull)', act_force='actuator force from MuJoCo',
                             act_slack='id-clf-qp: s in B+(M qdd + h) - u = s (nan otherwise)',
                             clf_slack='id-clf-qp: CLF slack (nan otherwise)', V='id-clf-qp: Lyapunov value',
                             qp_ok='QP solved (id-clf-qp)', fallback='QP failed (zero input applied)',
                             solve_ms='controller wall time, ms'))
        self.wall0 = time.time()

    def mark(self, kind, t, **kw):
        if kind == 'reset':
            self.segment += 1
        self.events.append(dict(kind=kind, t=t, segment=self.segment, **kw))

    def record(self, hx, name):
        if self.n == self.cap:                          # grow by doubling
            self.cap *= 2
            for k, a in self.buf.items():
                self.buf[k] = np.concatenate([a, np.zeros_like(a)])
        d, i, k, b = hx.d, hx.info, self.n, self.buf
        b['t'][k] = d.time; b['wall'][k] = time.time() - self.wall0
        b['ctrl'][k] = NAMES.index(name); b['segment'][k] = self.segment
        b['target'][k] = hx.target(); b['tip'][k] = hx.tip(); b['tip_vel'][k] = hx.jac() @ d.qvel
        b['q'][k] = d.qpos; b['qd'][k] = d.qvel
        b['u'][k] = d.ctrl; b['act_force'][k] = d.actuator_force
        b['act_slack'][k] = i.get('act_slack', np.nan); b['clf_slack'][k] = i.get('clf_slack', np.nan)
        b['V'][k] = i.get('V', np.nan)
        b['qp_ok'][k] = i.get('qp_ok', True); b['fallback'][k] = i.get('fallback', False)
        b['solve_ms'][k] = i.get('solve_ms', np.nan)
        self.n += 1

    def save(self):
        if not self.n:
            return
        meta = dict(self.meta, events=self.events, ticks=self.n)
        np.savez_compressed(self.path, meta=np.array(json.dumps(meta)), **{k: a[:self.n] for k, a in self.buf.items()})
        print(f'log: {self.n} ticks ({self.n * self.meta["dt"]:.0f} s) -> {self.path}', flush=True)


def log_path(arg, tag=''):
    if arg != 'auto':
        p = Path(arg)
        return p.with_name(f'{p.stem}_{tag}{p.suffix or ".npz"}') if tag else p.with_suffix('.npz')
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    return HERE / 'logs' / f'helix9_{stamp}{"_" + tag if tag else ""}.npz'


def headless(seconds, kp, robot, only=None, log=None, argv=None):
    """Scripted target: from the settled tip, glide to 4 cm off and circle it (radius 4 cm, 6 s period) in the
    horizontal plane through the resting tip. Prints the mean and 95th-percentile tip-to-target distance after the
    first second."""
    for name in (only or NAMES):
        hx = Helix(robot, kp)
        hx.settle()
        c0, err, slack, t0 = hx.start_tip, [], [], time.time()
        rl = RunLog(log_path(log, name), hx, robot, argv) if log else None
        for k in range(round(seconds / hx.dt)):
            t = k * hx.dt
            ramp = min(t / 1.0, 1.0)
            ang = 2 * np.pi * t / 6.0
            hx.d.mocap_pos[hx.mocap] = c0 + 0.04 * ramp * np.array([np.cos(ang), np.sin(ang), 0.0])
            u = hx.step(name)
            if rl:
                rl.record(hx, name)
            if t >= 1.0:
                err.append(np.linalg.norm(hx.target() - hx.tip()))
                slack.append(np.sum(u > -1e-4))
        e = 1e3 * np.array(err)
        print(f'{name:10s} mean {e.mean():6.1f} mm   p95 {np.percentile(e, 95):6.1f} mm   slack cables '
              f'{np.mean(slack):.1f}/9   solver failures {hx.fails}   ({time.time() - t0:.0f} s wall)', flush=True)
        if rl:
            rl.save()


def interactive(name, kp, robot, log=None, argv=None):
    hx = Helix(robot, kp)
    print(f'robot: hinge springs x{robot["bend"]:g}, compression springs x{robot["axial"]:g}, hinge damping '
          f'{robot["hinge_damping"]} N m s/rad, compression damping {robot["slide_damping"]} N s/m; Kp {hx.kp:g}',
          flush=True)
    print(f'settling the robot for {robot["settle"]:g} s of simulated time ...', flush=True)
    hx.settle()
    rl = RunLog(log_path(log), hx, robot, argv) if log else None
    if rl:
        rl.mark('start', hx.d.time, controller=name)
        print('logging every control tick; the file is written when the window closes (or on Ctrl-C)', flush=True)
    state = {'name': name, 'reset': False}
    keys = {321 + i: n for i, n in enumerate(NAMES)}           # keypad 1-5

    def on_key(code):
        if code in keys:
            state['name'] = keys[code]
            if rl:
                rl.mark('switch', hx.d.time, controller=state['name'])
            print(f'controller -> {state["name"]}', flush=True)
        elif code == 320:                                       # keypad 0
            state['reset'] = True

    print(__doc__.split('Robot defaults')[0], flush=True)
    print(f'controller: {name}', flush=True)
    try:
        _run_viewer(hx, state, on_key, 1.0 / 60.0, rl)
    except KeyboardInterrupt:
        pass
    finally:
        if rl:
            rl.save()


def _run_viewer(hx, state, on_key, frame, rl):
    import mujoco.viewer
    last_print, wall0, sim0 = 0.0, time.time(), hx.d.time
    with mujoco.viewer.launch_passive(hx.m, hx.d, key_callback=on_key) as viewer:
        while viewer.is_running():
            t_frame = time.time()
            if state['reset']:
                hx.settle()
                state['reset'] = False
                if rl:
                    rl.mark('reset', hx.d.time, controller=state['name'])
                wall0, sim0, last_print = time.time(), hx.d.time, 0.0
            u = None
            with viewer.lock():
                for _ in range(round(frame / hx.dt)):
                    u = hx.step(state['name'])
                    if rl:
                        rl.record(hx, state['name'])
            viewer.sync()
            if hx.d.time - last_print >= 0.5:
                last_print = hx.d.time
                rtf = (hx.d.time - sim0) / max(time.time() - wall0, 1e-9)
                print(f't {hx.d.time:6.1f} s  {state["name"]:9s}  tip-target '
                      f'{1e3 * np.linalg.norm(hx.target() - hx.tip()):6.1f} mm  slack cables {int(np.sum(u > -1e-4))}/9'
                      f'  real-time x{rtf:.2f}', flush=True)
            time.sleep(max(0.0, frame - (time.time() - t_frame)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--controller', choices=NAMES, default='id-clf-qp')
    ap.add_argument('--kp', type=float, default=None, help="Kp for every controller (Kd = 2 sqrt(Kp)); default robot.py's 90")
    ap.add_argument('--bend-stiffness', type=float, default=10.0,
                    help='multiply the 24 hinge springs (0.0642 N m/rad each); one cable at full pull is ~2.1 N m')
    ap.add_argument('--axial-stiffness', type=float, default=10.0, help='multiply the 12 compression springs (248.8 N/m)')
    ap.add_argument('--hinge-damping', type=float, default=0.1, help='damping of each of the 24 hinges, N m s/rad '
                    '(model file: 1.0, which makes the arm creep like it is in honey)')
    ap.add_argument('--slide-damping', type=float, default=20.0, help='damping of each compression joint, N s/m (model file: 60)')
    ap.add_argument('--settle', type=float, default=SETTLE_S, help='seconds of zero-tension settling before control starts')
    ap.add_argument('--original', action='store_true', help='the model file as is: springs x1, damping 1.0 / 60, 5 s settle')
    ap.add_argument('--headless', type=float, metavar='SECONDS', help='no window: scripted target, print errors')
    ap.add_argument('--only', nargs='+', choices=NAMES, help='with --headless: run only these controllers')
    ap.add_argument('--log', nargs='?', const='auto', metavar='PATH',
                    help='record every control tick to a compressed .npz (default helix9/logs/helix9_<date>-<time>.npz; '
                         'with --headless, one file per controller)')
    a = ap.parse_args()
    robot = dict(bend=a.bend_stiffness, axial=a.axial_stiffness, hinge_damping=a.hinge_damping,
                 slide_damping=a.slide_damping, settle=a.settle)
    if a.original:
        robot = dict(ORIGINAL_ROBOT)
    if a.headless:
        headless(a.headless, a.kp, robot, a.only, a.log, sys.argv)
    else:
        interactive(a.controller, a.kp, robot, a.log, sys.argv)
