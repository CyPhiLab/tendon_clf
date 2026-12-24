"""mjtrajopt adapter for tendon_clf's robots: the same plant robot.Robot simulates, for any robot name.

The model is compiled from the robot's XML with a position sensor on its tracked site (robot.task_site_name), then given
the edits robot.Robot makes in python (passive stiffness/damping, base height, timestep, solver options), so rollouts
match Robot's own simulation; check_equivalence() verifies it bitwise. The start state is Robot's initial state after
initialize_simulation_state(). The decision variables are the controller's inputs u, mapped to ctrl as
Robot.apply_control_input does:
  tendon robots (spirob_horz)  ctrl = clip(u)                 DirectControl on the controller bounds
  other robots (tendon, helix) ctrl = B_applied clip(u)       AffineControl(J = B_applied), bounds = controller bounds
  muscle robots (myofinger)    u = muscle excitations          DirectControl on ctrl in [0, 1]
Muscle robots are planned in excitations (MuJoCo rolls out the activation state). Their controllers command
activations, which Robot converts to excitations through its activation inversion, so a plan's tip path is feasible
for them; only the plan's input units differ.

    from planning.robot_mjtrajopt import make
    system, controls, x0 = make('helix', control_dt=0.02)
"""
import contextlib
import io
import sys
from pathlib import Path

import mujoco
import numpy as np
from mjtrajopt import AffineControl, DirectControl, System

ROOT = Path(__file__).resolve().parents[1]
# Robots whose benchmark start state is their Robot initial state settled for this long at zero input (helix sags 7 cm
# from its initial pose with no input, so that pose cannot be held). Controllers in track_plan.py start there too.
START_SETTLE = {'helix': 5.0}
# Robots evaluated through their demo loops (helix9/demo.py, myohand/demo.py; tools/sequence_demo_robots.py), as in the
# paper's set-point results: the plant is the demo's (its XML and passive settings) and the start state is the demo's
# settled start (zero input for 15 s on helix9, 5 s on the MyoHand). track_plan.py tracks their plans in the same loops.
DEMO_ROBOTS = ('helix9', 'myohand', 'myohand5')
TIP = 'tip_pos'      # sensor name of the tracked site's world position
# Model arrays robot.Robot may edit after compiling (see Robot.__init__ / initialize_simulation_state).
COPIED = ('jnt_stiffness', 'dof_damping', 'body_pos', 'body_quat', 'actuator_gear', 'actuator_ctrlrange',
          'actuator_ctrllimited', 'tendon_frictionloss', 'tendon_damping', 'tendon_stiffness', 'dof_frictionloss',
          'dof_armature', 'geom_solref', 'geom_solimp', 'geom_friction', 'jnt_range', 'jnt_solref', 'jnt_solimp',
          'qpos_spring')


def demo_plant(name):
    """The demo loop's simulated robot (helix9/demo.py's Helix, myohand/demo.py's Hand), settled at its start."""
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / 'tools'))
    import sequence_demo_robots as sdr
    with contextlib.chdir(ROOT):
        hx, _, _ = sdr.make(name)
    return hx


def robot_instance(name, control_scheme='id_clf_qp'):
    """robot.Robot after initialize_simulation_state() (applies its python-side model edits, settles its start pose).
    Demo robots: the demo's ID-CLF-QP Robot, whose model and data are the demo's settled plant."""
    if name in DEMO_ROBOTS:
        return demo_plant(name).robots['id-clf-qp']
    sys.path.insert(0, str(ROOT))
    from robot import Robot  # noqa: E402
    with contextlib.chdir(ROOT), contextlib.redirect_stdout(io.StringIO()):
        r = Robot(name, control_scheme)
        r.initialize_simulation_state()
        return r


def model_path(r):
    from robot import Robot
    rel = Robot.MODEL_PATH_OVERRIDES.get(r.model_name)
    if rel is None:
        rel = Path('mujoco_models') / r.model_name / f'{r.model_name}_control.xml'
    return ROOT / rel


def make(name='spirob_horz', control_dt=0.02, robot=None):
    """(System, ControlMap, x0) for robot `name`. ``robot``: an existing robot_instance(name) to copy the plant from."""
    r = robot or robot_instance(name)
    spec = mujoco.MjSpec.from_file(str(model_path(r)))
    s = spec.add_sensor()
    s.name, s.type, s.objtype, s.objname = TIP, mujoco.mjtSensor.mjSENS_FRAMEPOS, mujoco.mjtObj.mjOBJ_SITE, r.task_site_name
    m = spec.compile()
    src = r.model
    for f in ('timestep', 'gravity', 'integrator', 'cone', 'solver', 'iterations', 'tolerance', 'noslip_iterations',
              'disableflags', 'enableflags', 'impratio'):
        setattr(m.opt, f, getattr(src.opt, f))
    for f in COPIED:
        getattr(m, f)[:] = getattr(src, f)
    system = System(m, control_dt=control_dt, name=r.model_name)
    lo, hi = np.asarray(r.lower_bounds, float), np.asarray(r.upper_bounds, float)
    hold = np.clip(np.zeros(len(lo)), lo, hi)
    if r.model_name in r.MUSCLE_ROBOTS:
        controls = DirectControl(m, lo=m.actuator_ctrlrange[:, 0], hi=m.actuator_ctrlrange[:, 1], hold=np.zeros(m.nu))
    elif r.model_name in r.TENDON_ROBOTS:
        controls = DirectControl(m, lo=lo, hi=hi, hold=r.data.ctrl.copy() if np.any(r.data.ctrl) else m.actuator_ctrlrange[:, 1])
    else:
        controls = AffineControl(np.asarray(r.B_applied, float), np.zeros(m.nu), lo, hi, hold=hold)
    if r.model_name in DEMO_ROBOTS:   # hold = the demo's settle input (zero tension / zero excitation)
        controls.hold = np.clip(np.zeros(controls.nu), controls.bounds.lo, controls.bounds.hi)
    x0 = system.initial_state(qpos=r.data.qpos.copy(), qvel=r.data.qvel.copy(), ctrl=controls.to_ctrl(controls.u_hold()),
                              settle_s=START_SETTLE.get(r.model_name, 0.0))
    if m.na:   # carry Robot's activation state (initial_state resets it)
        d = mujoco.MjData(m)
        system.set_state(d, x0, forward=False)
        d.act[:] = r.data.act
        mujoco.mj_forward(m, d)
        x0 = system.get_state(d)
    return system, controls, x0


def start_tip(name):
    """Tracked-site position at the benchmark start state (make()'s x0)."""
    system, controls, x0 = make(name)
    d = mujoco.MjData(system.model)
    system.set_state(d, x0)
    return d.sensordata[system.model.sensor_adr[system.model.sensor(TIP).id]:][:3].copy()


def check_equivalence(name='spirob_horz', seconds=4.0, seed=0):
    """Max tip difference (m) between robot.Robot's own stepping and mjtrajopt's rollout under the same piecewise-
    constant random inputs within the controller bounds. Should be 0."""
    from mjtrajopt import Sim
    r = robot_instance(name)
    system, controls, x0 = make(name, robot=r)
    rng = np.random.default_rng(seed)
    N = int(round(seconds / system.control_dt))
    lo, hi = controls.bounds.lo, controls.bounds.hi
    U = np.repeat(rng.uniform(lo, hi, (N // 25 + 1, len(lo))), 25, axis=0)[:N]
    with Sim(system, controls, nthread=1) as sim:
        _, w0 = sim.initial(x0, U[0])
        tr = sim.run(x0, U, w0)
    nq = system.model.nq
    d = r.data
    muscle = r.model_name in r.MUSCLE_ROBOTS
    apply = (lambda u: d.ctrl.__setitem__(slice(None), u)) if muscle else r.apply_control_input   # muscles: excitations
    nv, na = r.model.nv, r.model.na
    d.qpos[:], d.qvel[:] = x0[1:1 + nq], x0[1 + nq:1 + nq + nv]    # start Robot from the benchmark start state too
    if na:
        d.act[:] = x0[1 + nq + nv:1 + nq + nv + na]
    d.time = x0[0]
    apply(U[0])
    mujoco.mj_forward(r.model, d)
    d.qacc_warmstart[:] = w0
    qs = [d.qpos.copy()]
    for k in range(N):
        apply(U[k])
        for _ in range(system.substeps):
            mujoco.mj_step(r.model, d)
        qs.append(d.qpos.copy())
    dd = mujoco.MjData(r.model)
    site = r.task_site_name
    diff = 0.0
    for qa, qb in zip(qs, tr.x[:, 1:1 + nq]):
        tips = []
        for q in (qa, qb):
            dd.qpos[:] = q
            mujoco.mj_kinematics(r.model, dd)
            tips.append(dd.site(site).xpos.copy())
        diff = max(diff, float(np.abs(tips[0] - tips[1]).max()))
    return diff
