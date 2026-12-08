"""mjtrajopt adapter for tendon_clf's SpiRob (spirob_horz): the same plant the controllers run on.

The model is compiled from tendon_clf's XML with a position sensor on the tracked site, then given the edits
robot.Robot makes in python (passive stiffness/damping override, base height, timestep), so rollouts here match
robot.Robot's simulation. The start state is Robot's settled 'init' pose. Controls are the three tendon motors
directly (ctrl = u, as Robot.apply_control_input does for spirob_horz).

    from planning.spirob_mjtrajopt import make
    system, controls, x0 = make(control_dt=0.02)
"""
import contextlib
import io
import sys
from pathlib import Path

import mujoco
import numpy as np
from mjtrajopt import DirectControl, System, add_frame_sensors

ROOT = Path(__file__).resolve().parents[1]
ROBOT = 'spirob_horz'
TIP = 'tip_pos'      # sensor name of the tracked site's world position
# Model arrays robot.Robot may edit after compiling (see Robot.__init__ / initialize_simulation_state).
COPIED = ('jnt_stiffness', 'dof_damping', 'body_pos', 'body_quat', 'actuator_gear', 'actuator_ctrlrange',
          'tendon_frictionloss', 'tendon_damping', 'tendon_stiffness', 'dof_frictionloss', 'dof_armature',
          'geom_solref', 'geom_solimp', 'geom_friction', 'jnt_range', 'jnt_solref', 'jnt_solimp')


def _robot(control_scheme='id_clf_qp'):
    sys.path.insert(0, str(ROOT))
    from robot import Robot  # noqa: E402
    with contextlib.chdir(ROOT), contextlib.redirect_stdout(io.StringIO()):
        r = Robot(ROBOT, control_scheme)
        r.initialize_simulation_state()   # applies the python-side model edits and settles the 'init' pose
        return r


def make(control_dt=0.02, robot=None):
    """(System, DirectControl, x0). ``robot``: an existing robot.Robot to copy the plant from."""
    r = robot or _robot()
    from robot import SPIROB_TRACKED_SITE, Robot
    xml = ROOT / Robot.MODEL_PATH_OVERRIDES[ROBOT]
    spec = mujoco.MjSpec.from_file(str(xml))
    s = spec.add_sensor()
    s.name, s.type, s.objtype, s.objname = TIP, mujoco.mjtSensor.mjSENS_FRAMEPOS, mujoco.mjtObj.mjOBJ_SITE, SPIROB_TRACKED_SITE
    m = spec.compile()
    src = r.model
    m.opt.timestep = src.opt.timestep
    for f in ('gravity', 'integrator', 'cone', 'solver', 'iterations', 'tolerance', 'noslip_iterations',
              'disableflags', 'enableflags', 'impratio'):
        setattr(m.opt, f, getattr(src.opt, f))
    for name in COPIED:
        getattr(m, name)[:] = getattr(src, name)
    system = System(m, control_dt=control_dt, name=ROBOT)
    controls = DirectControl(m, hold=r.data.ctrl.copy() if np.any(r.data.ctrl) else m.actuator_ctrlrange[:, 1])
    x0 = system.initial_state(qpos=r.data.qpos.copy(), qvel=np.zeros(m.nv), ctrl=controls.to_ctrl(controls.u_hold()))
    return system, controls, x0


def check_equivalence(seconds=4.0, seed=0):
    """Max tip difference (m) between robot.Robot's own stepping and mjtrajopt's rollout under the same
    piecewise-constant random tensions. Should be ~0 (bitwise when the solver warm starts agree)."""
    from mjtrajopt import Sim
    r = _robot()
    system, controls, x0 = make(robot=r)
    from robot import SPIROB_TRACKED_SITE
    rng = np.random.default_rng(seed)
    N = int(round(seconds / system.control_dt))
    U = np.repeat(rng.uniform(-1.9, -0.1, (N // 25 + 1, 3)), 25, axis=0)[:N]
    with Sim(system, controls, nthread=1) as sim:
        _, w0 = sim.initial(x0, U[0])
        tr = sim.run(x0, U, w0)
    nq = system.model.nq
    q_traj = tr.x[:, 1:1 + nq]          # FULLPHYSICS state: time, qpos, qvel, ...
    d = r.data
    d.ctrl[:] = U[0]
    mujoco.mj_forward(r.model, d)
    d.qacc_warmstart[:] = w0
    qs = [d.qpos.copy()]
    for k in range(N):
        r.apply_control_input(U[k])
        for _ in range(system.substeps):
            mujoco.mj_step(r.model, d)
        qs.append(d.qpos.copy())
    # compare as tip positions (forward kinematics of each qpos on the robot's model)
    dd = mujoco.MjData(r.model); tips = []
    for qa, qb in zip(qs, q_traj):
        for q in (qa, qb):
            dd.qpos[:] = q; mujoco.mj_kinematics(r.model, dd); tips.append(dd.site(SPIROB_TRACKED_SITE).xpos.copy())
    tips = np.array(tips).reshape(-1, 2, 3)
    return float(np.abs(tips[:, 0] - tips[:, 1]).max())
