#!/usr/bin/env python3
"""MyoHand interactive demo: drag the red target sphere and watch the index fingertip follow it.

Robot: Robot('myohand') from robot.py: MyoSuite's MyoHand (right forearm and hand, 23 hinge joints, 39 muscles,
activation in [0, 1]), MuJoCo implicitfast at 500 Hz (mujoco_models/myohand/myohand_control.xml). The task is the index
fingertip (site IFtip). The controller runs every simulation step on fresh dynamics terms (mj_forward before each call);
robot.py inverts the muscle activation dynamics, so the controller commands activations.

Controllers (the repo's, in controllers/; pick with --controller, or switch live with the keypad keys 1-6):
  ic               impedance control: activations for the commanded tip acceleration, clipped to [0, 1]   (keypad 1)
  uic              unified impedance control (UOSC)                                                     (keypad 2)
  icqp             IC-QP: inverse dynamics with the activation limits inside the QP                     (keypad 3)
  clfqp            CLF-QP                                                                               (keypad 4)
  id-clf-qp        ours: ID-CLF-QP (default)                                                            (keypad 5)
  id-clf-qp+slack  ours with act_slack 300 (slack on the actuated inverse-dynamics rows)                (keypad 6)
Keypad 0 resets the hand to its settled start.

All use robot.py's myohand settings, copied from the MyoSuite finger and not tuned for the hand: Kp 400, Kd 2 sqrt(Kp).

Mouse: double-click the red sphere to select it, then hold Ctrl and drag with the RIGHT button to move it. Space pauses.
On macOS run it with `mjpython myohand/demo.py` instead of `python`.

Every run starts from the hand settled for 5 s at zero activation (it sags under gravity). Targets far from where the
fingertip can go are simply out of reach; the quick test found every controller stalls on moves of 15 cm or more.

Headless check (no window): python myohand/demo.py --headless 6   runs every controller on a scripted target (a 2 cm
step from the settled fingertip, then a 1.5 cm circle) and prints the tracking error.

Logging: --log records every control tick (target, tip, joint state, activations, controls, muscle forces) to one
compressed .npz in myohand/logs/ (or --log PATH); controller switches and resets are marked.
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

XML = REPO / 'mujoco_models' / 'myohand' / 'myohand_control.xml'
XML5 = REPO / 'mujoco_models' / 'myohand' / 'myohand5_control.xml'
TIPS5 = ('THtip', 'IFtip', 'MFtip', 'RFtip', 'LFtip')     # Robot('myohand5')'s task sites, in its task order
# name -> (controller class, Robot control_scheme, extra robot attributes)
CONTROLLERS = {
    'ic': (ImpedanceController, 'impedance', {}),
    'uic': (UOSCController, 'uosc', {}),
    'icqp': (ImpedanceQPController, 'impedance_QP', {}),
    'clfqp': (CLFQPController, 'clf_qp', {}),
    # CLF-QP solved over u (controllers/clf_qp_u.py): the CLF-QP baseline on the five-tip hand, where the form over mu
    # is infeasible at nearly every step and applies zero input.
    'clfqp-u': (CLFQPUController, 'clf_qp', {}),
    'id-clf-qp': (IDCLFQPController, 'id_clf_qp', {}),
    'id-clf-qp+slack': (IDCLFQPController, 'id_clf_qp', {'act_slack': 300.0}),
}
NAMES = tuple(CONTROLLERS)
SETTLE_S = 5.0


def _quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


class Hand:
    """One simulated MyoHand shared by a Robot per controller (each with its control scheme's weights)."""

    ROBOT, XML_PATH = 'myohand', XML

    def __init__(self, kp=None):
        self.robots = {}
        for name, (_, scheme, extra) in CONTROLLERS.items():
            r = _quiet(Robot, self.ROBOT, scheme, model_path=self.XML_PATH)
            if not self.robots:
                self.m, self.d = r.model, r.data
            else:
                r.model, r.data = self.m, self.d
            for k, v in extra.items():
                setattr(r, k, v)
            if kp is not None:
                r.Kp, r.Kd = float(kp), 2.0 * np.sqrt(kp)
            self.robots[name] = r
        self.controllers = {name: cls() for name, (cls, _, _) in CONTROLLERS.items()}
        self._init_sites()
        self.dt = self.m.opt.timestep
        self.kp = self.robots['id-clf-qp'].Kp
        self.fails = 0
        self.info = {}
        self._prev, self._last = None, None

    def _init_sites(self):
        self.site = self.m.site('IFtip').id
        self.mocap = self.m.body('target').mocapid[0]

    def settle(self):
        mujoco.mj_resetData(self.m, self.d)
        self.d.ctrl[:] = 0.0
        for _ in range(round(SETTLE_S / self.dt)):
            mujoco.mj_step(self.m, self.d)
        self.d.qvel[:] = 0.0
        self.d.time = 0.0
        mujoco.mj_forward(self.m, self.d)
        self.d.mocap_pos[self.mocap] = self.tip()
        self.start_tip = self.tip()
        self._prev, self._last = None, None

    def tip(self):
        return self.d.site_xpos[self.site].copy()

    def target(self):
        return self.d.mocap_pos[self.mocap].copy()

    def jac(self):
        jp = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jp, None, self.site)
        return jp

    def step(self, name):
        if name != self._last:
            self._prev, self._last = None, name
        mujoco.mj_forward(self.m, self.d)
        twist = self.target() - self.tip()
        z = np.zeros(twist.size)
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()) as out:
            res = self.controllers[name](self.robots[name], z, z, twist, self._prev)
        failed = 'DAQP' in out.getvalue() or 'failed' in out.getvalue()
        self.fails += failed
        self.info = {'solve_ms': 1e3 * (time.perf_counter() - t0), 'qp_ok': not failed,
                     'V': getattr(res, 'lyapunov_value', None)}
        self._prev = res.previous_solution
        mujoco.mj_step(self.m, self.d)


class Hand5(Hand):
    """The five-fingertip MyoHand, Robot('myohand5'): the task is the 15 stacked fingertip positions (thumb, index,
    middle, ring, little) and each tip has its own mocap target. tip(), target() and jac() are stacked (15,) / (15, nv);
    mocap holds the five target ids, so mocap_pos[mocap] = (5, 3) targets. Same loop and settle as Hand."""
    ROBOT, XML_PATH = 'myohand5', XML5

    def _init_sites(self):
        self.sites = np.array([self.m.site(n).id for n in TIPS5])
        self.site = self.sites                       # render code indexes site_xpos[site] -> (5, 3)
        self.mocap = np.array([self.m.body(f'target_{n}').mocapid[0] for n in TIPS5])

    def tip(self):
        return self.d.site_xpos[self.sites].ravel().copy()

    def target(self):
        return self.d.mocap_pos[self.mocap].ravel().copy()

    def jac(self):
        jp = np.zeros((3, self.m.nv))
        rows = []
        for sid in self.sites:
            mujoco.mj_jacSite(self.m, self.d, jp, None, sid)
            rows.append(jp.copy())
        return np.vstack(rows)

    def settle(self):
        mujoco.mj_resetData(self.m, self.d)
        self.d.ctrl[:] = 0.0
        for _ in range(round(SETTLE_S / self.dt)):
            mujoco.mj_step(self.m, self.d)
        self.d.qvel[:] = 0.0
        self.d.time = 0.0
        mujoco.mj_forward(self.m, self.d)
        self.d.mocap_pos[self.mocap] = self.d.site_xpos[self.sites]
        self.start_tip = self.tip()
        self._prev, self._last = None, None


class RunLog:
    def __init__(self, path, hx, argv):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        nu, nv = hx.m.nu, hx.m.nv
        f64, f32, i32 = np.float64, np.float32, np.int32
        self.spec = dict(t=((), f64), ctrl=((), i32), segment=((), i32), target=((3,), f64), tip=((3,), f32),
                         tip_vel=((3,), f32), q=((nv,), f32), qd=((nv,), f32), act=((nu,), f32), u=((nu,), f32),
                         force=((nu,), f32), qp_ok=((), np.bool_), solve_ms=((), f32))
        self.n, self.cap = 0, 30000
        self.buf = {k: np.zeros((self.cap,) + sh, dt) for k, (sh, dt) in self.spec.items()}
        self.segment, self.events = 0, []
        self.meta = dict(created=datetime.datetime.now().isoformat(timespec='seconds'), argv=argv,
                         controllers=list(NAMES), kp=hx.kp, dt=hx.dt, nu=nu, nv=nv,
                         muscles=[hx.m.actuator(i).name for i in range(nu)],
                         joints=[hx.m.joint(i).name for i in range(hx.m.njnt)],
                         columns=dict(act='muscle activations', u='ctrl (muscle excitation after the activation '
                                      'inversion)', force='actuator force (N, negative = pulling)'))

    def mark(self, kind, t, **kw):
        if kind == 'reset':
            self.segment += 1
        self.events.append(dict(kind=kind, t=t, segment=self.segment, **kw))

    def record(self, hx, name):
        if self.n == self.cap:
            self.cap *= 2
            for k, a in self.buf.items():
                self.buf[k] = np.concatenate([a, np.zeros_like(a)])
        d, b, k = hx.d, self.buf, self.n
        b['t'][k] = d.time; b['ctrl'][k] = NAMES.index(name); b['segment'][k] = self.segment
        b['target'][k] = hx.target(); b['tip'][k] = hx.tip(); b['tip_vel'][k] = hx.jac() @ d.qvel
        b['q'][k] = d.qpos; b['qd'][k] = d.qvel; b['act'][k] = d.act; b['u'][k] = d.ctrl
        b['force'][k] = d.actuator_force; b['qp_ok'][k] = hx.info.get('qp_ok', True)
        b['solve_ms'][k] = hx.info.get('solve_ms', np.nan)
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
    return HERE / 'logs' / f'myohand_{stamp}{"_" + tag if tag else ""}.npz'


def headless(seconds, kp, only=None, log=None, argv=None):
    for name in (only or NAMES):
        hx = Hand(kp)
        hx.settle()
        c0, err, t0 = hx.start_tip, [], time.time()
        rl = RunLog(log_path(log, name), hx, argv) if log else None
        for k in range(round(seconds / hx.dt)):
            t = k * hx.dt
            ang = 2 * np.pi * max(t - 1.0, 0.0) / 4.0
            off = np.array([0.0, 0.0, 0.02]) if t >= 0.2 else np.zeros(3)
            if t >= 1.0:
                off = off + 0.015 * np.array([np.cos(ang) - 1.0, 0.0, np.sin(ang)])
            hx.d.mocap_pos[hx.mocap] = c0 + off
            hx.step(name)
            if rl:
                rl.record(hx, name)
            if t >= 0.7:
                err.append(np.linalg.norm(hx.target() - hx.tip()))
        e = 1e3 * np.array(err)
        print(f'{name:16s} mean {np.nanmean(e):7.1f} mm   p95 {np.nanpercentile(e, 95):7.1f} mm   QP failures {hx.fails}'
              f'   ({time.time() - t0:.0f} s wall)', flush=True)
        if rl:
            rl.save()


def interactive(name, kp, log=None, argv=None):
    import mujoco.viewer
    hx = Hand(kp)
    print(f'settling the hand for {SETTLE_S:g} s of simulated time ...', flush=True)
    hx.settle()
    rl = RunLog(log_path(log), hx, argv) if log else None
    if rl:
        rl.mark('start', hx.d.time, controller=name)
    state = {'name': name, 'reset': False}
    keys = {321 + i: n for i, n in enumerate(NAMES)}           # keypad 1-6

    def on_key(code):
        if code in keys:
            state['name'] = keys[code]
            if rl:
                rl.mark('switch', hx.d.time, controller=state['name'])
            print(f'controller -> {state["name"]}', flush=True)
        elif code == 320:                                       # keypad 0
            state['reset'] = True

    print(__doc__.split('Every run starts')[0], flush=True)
    print(f'controller: {name}', flush=True)
    frame = 1.0 / 60.0
    last_print, wall0, sim0 = 0.0, time.time(), hx.d.time
    try:
        with mujoco.viewer.launch_passive(hx.m, hx.d, key_callback=on_key) as viewer:
            viewer.cam.lookat[:] = hx.start_tip + np.array([0.05, 0.0, 0.0])
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.55, 120.0, -15.0
            while viewer.is_running():
                t_frame = time.time()
                if state['reset']:
                    hx.settle()
                    state['reset'] = False
                    if rl:
                        rl.mark('reset', hx.d.time, controller=state['name'])
                    wall0, sim0, last_print = time.time(), hx.d.time, 0.0
                with viewer.lock():
                    for _ in range(round(frame / hx.dt)):
                        hx.step(state['name'])
                        if rl:
                            rl.record(hx, state['name'])
                viewer.sync()
                if hx.d.time - last_print >= 0.5:
                    last_print = hx.d.time
                    rtf = (hx.d.time - sim0) / max(time.time() - wall0, 1e-9)
                    print(f't {hx.d.time:6.1f} s  {state["name"]:15s}  tip-target '
                          f'{1e3 * np.linalg.norm(hx.target() - hx.tip()):6.1f} mm  mean activation '
                          f'{hx.d.act.mean():.2f}  real-time x{rtf:.2f}', flush=True)
                time.sleep(max(0.0, frame - (time.time() - t_frame)))
    except KeyboardInterrupt:
        pass
    finally:
        if rl:
            rl.save()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--controller', choices=NAMES, default='id-clf-qp')
    ap.add_argument('--kp', type=float, default=None, help="Kp for every controller (Kd = 2 sqrt(Kp)); default robot.py's 400")
    ap.add_argument('--headless', type=float, metavar='SECONDS', help='no window: scripted target, print errors')
    ap.add_argument('--only', nargs='+', choices=NAMES, help='with --headless: run only these controllers')
    ap.add_argument('--log', nargs='?', const='auto', metavar='PATH',
                    help='record every control tick to a compressed .npz (default myohand/logs/myohand_<date>-<time>.npz)')
    a = ap.parse_args()
    if a.headless:
        headless(a.headless, a.kp, a.only, a.log, sys.argv)
    else:
        interactive(a.controller, a.kp, a.log, sys.argv)
