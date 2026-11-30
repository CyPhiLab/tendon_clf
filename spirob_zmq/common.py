import math
from pathlib import Path

import mujoco
import numpy as np

from spirob_zmq.tendon_friction import TendonFriction

MOTOR_COMMAND = '/spirob/motor_command'
MOTOR_STATE = '/spirob/motor_state'
ROBOT_STATE = '/spirob/robot_state'
SITE_MEASUREMENT = '/spirob/site_measurement'
TRUE_STATE = '/spirob/true_state'
INITIAL_STATE = '/spirob/initial_state'
VICON_RAW = '/spirob/vicon_raw'
EKF_DIAGNOSTICS = '/spirob/ekf_diagnostics'
TRACKING_STATE = '/spirob/tracking_state'
TARGET_STATE = '/spirob/target_state'

class ProfileParams:
    """Stands in for a Node outside the node graph: parameters come from a robot profile."""

    def __init__(self, robot=None, **overrides):
        from spirob_zmq.robots import DEFAULT_ROBOT, ROBOTS
        self._profile = dict(ROBOTS[robot or DEFAULT_ROBOT], **overrides)

    def declare_parameter(self, name, default=None):
        return self._profile.get(name, default)

    def get_logger(self):
        return self

    def info(self, text, **kw):
        print(text)

    warn = error = info


def load_model(node, drive_model=None):
    """The robot model with the profile's overrides.

    drive_model ('current' or 'motor', see spirob_zmq.drive) defaults to the node's `drive_model`
    parameter. Nodes that only need the robot's kinematics or the current-source actuator law (pose fit,
    controller, viewer) pass drive_model='current'.
    """
    from spirob_zmq import drive

    model_path = node.declare_parameter('model_path')
    if not Path(model_path).exists():
        node.get_logger().error(f"Model file not found: {model_path}")
        raise FileNotFoundError(f"Model file not found: {model_path}")

    if drive_model is None:
        drive_model = node.declare_parameter('drive_model', 'current') or 'current'
    model = drive.load(model_path, node, drive_model)
    # Joint overrides apply to the robot's joints only (the motor model's drive joints come after them)
    n_robot = drive.robot_nq(model)
    timestep = node.declare_parameter('model_timestep')
    if timestep is not None:
        timestep = float(timestep)
        if not np.isfinite(timestep) or timestep <= 0:
            raise ValueError('model_timestep must be finite and positive')
        model.opt.timestep = timestep

    stiffness = node.declare_parameter('joint_stiffness')
    if stiffness is not None:
        model.jnt_stiffness[:n_robot] = stiffness
    damping = node.declare_parameter('joint_damping')
    if damping is not None:
        model.dof_damping[:n_robot] = damping
    for name, values in (('joint_stiffness_scale', model.jnt_stiffness[:n_robot]),
                         ('joint_damping_scale', model.dof_damping[:n_robot])):
        scale = float(node.declare_parameter(name, 1.0))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f'{name} must be finite and positive')
        values[:] *= scale
    frictionloss = node.declare_parameter('joint_frictionloss')
    if frictionloss is not None:
        model.dof_frictionloss[:n_robot] = frictionloss
    tendon_frictionloss = node.declare_parameter('tendon_frictionloss')
    if tendon_frictionloss is not None:
        model.tendon_frictionloss[:] = tendon_frictionloss
    # Friction constraint impedance [d0, dwidth]; MuJoCo's default lets a tendon creep under any load,
    # (0.999, 0.9999) makes it stick (about 100x less creep)
    tendon_friction_solimp = node.declare_parameter('tendon_friction_solimp')
    if tendon_friction_solimp is not None:
        model.tendon_solimp_fri[:, :2] = tendon_friction_solimp
    ctrlrange = node.declare_parameter('actuator_ctrlrange')
    if ctrlrange is not None:
        model.actuator_ctrlrange[:] = ctrlrange
        model.actuator_ctrllimited[:] = 1
    model.opt.gravity[:] = node.declare_parameter('gravity', [0.0, 0.0, -9.81])
    base_height = node.declare_parameter('base_height')
    if base_height is not None:
        model.body_pos[model.body('segment_1__configuration_default').id][2] = base_height
    return model


def marker_sites(node):
    """Marker sites to label and track: the estimator's site_names, then those on the robot it does not use."""
    return list(node.declare_parameter('site_names')) + list(node.declare_parameter('unpublished_sites', []) or [])


def rest_state(node, model, data):
    settle_time = node.declare_parameter('settle_time', 0.0)
    key_name = node.declare_parameter('init_key', 'init')
    mujoco.mj_resetData(model, data)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, key_name)
    if key_id < 0:
        raise ValueError(f"Keyframe '{key_name}' not found")

    data.qpos[:] = model.key_qpos[key_id]
    data.qvel[:] = 0.0
    friction = load_tendon_friction(node, model)
    n = int(round(settle_time / model.opt.timestep))
    if friction is None:
        for _ in range(n):
            mujoco.mj_step(model, data)
    else:
        step_current(model, data, np.zeros(model.nu), n, VoltageLimit(node), friction)
    data.time = 0.0
    forward_actuation(model, data, friction)


def substeps(model, period):
    n = max(1, int(round(period / model.opt.timestep)))
    if not math.isclose(n * model.opt.timestep, period, rel_tol=1e-6):
        raise ValueError(f'tick period {period} is not a multiple of the model timestep '
                         f'{model.opt.timestep}')
    return n


class ActuatorLaw:
    """force = clip(k_v * ctrl - k_e * actuator_velocity, forcerange), at steady-state act."""

    def __init__(self, model):
        self.model = model
        nu = model.nu
        self.has_act = model.na > 0
        if self.has_act and not (model.na == nu and np.all(model.actuator_actnum == 1)):
            raise ValueError('ActuatorLaw expects one activation per actuator')
        data = mujoco.MjData(model)
        f_u, _, act_u = self._steady(data, -1.0, 0.0)
        self.k_v = -f_u
        self.a_u = -act_u if self.has_act else np.zeros(nu)
        f_v, v, act_v = self._steady(data, 0.0, 0.01)
        safe_v = np.where(v == 0, 1.0, v)
        self.k_e = np.where(np.abs(v) > 1e-12, -f_v / safe_v, 0.0)
        self.a_v = np.where(np.abs(v) > 1e-12, act_v / safe_v, 0.0) if self.has_act else np.zeros(nu)
        limited = model.actuator_forcelimited.astype(bool)
        self.f_min = np.where(limited, model.actuator_forcerange[:, 0], -np.inf)
        self.f_max = np.where(limited, model.actuator_forcerange[:, 1], np.inf)
        ctrl_limited = model.actuator_ctrllimited.astype(bool)
        self.u_min = np.where(ctrl_limited, model.actuator_ctrlrange[:, 0], -np.inf)
        self.u_max = np.where(ctrl_limited, model.actuator_ctrlrange[:, 1], np.inf)
        f, v, act = self._steady(data, -1.0, -0.005)
        self.affine = bool(np.allclose(self.force(-1.0, v), f, atol=1e-9, rtol=1e-6)
                           and (not self.has_act
                                or np.allclose(self.steady_act(-1.0, v), act, atol=1e-9, rtol=1e-6)))

    def _steady(self, data, ctrl, qvel):
        m = self.model
        data.ctrl[:] = ctrl
        data.qvel[:] = qvel
        data.act[:] = 0.0
        mujoco.mj_forward(m, data)
        if self.has_act:
            adot0 = data.act_dot.copy()
            data.act[:] = 1.0
            mujoco.mj_forward(m, data)
            slope = data.act_dot - adot0
            data.act[:] = np.where(slope != 0, -adot0 / np.where(slope == 0, 1, slope), 0.0)
            mujoco.mj_forward(m, data)
        return data.actuator_force.copy(), data.actuator_velocity.copy(), data.act.copy()

    def force(self, ctrl, actuator_velocity):
        return np.clip(self.k_v * ctrl - self.k_e * actuator_velocity, self.f_min, self.f_max)

    def steady_act(self, ctrl, actuator_velocity):
        return self.a_u * ctrl + self.a_v * actuator_velocity

    def ctrl_bounds(self, u_min, u_max, actuator_velocity):
        lo = self.u_min.copy() if u_min is None else np.full(len(self.k_v), float(u_min))
        hi = self.u_max.copy() if u_max is None else np.full(len(self.k_v), float(u_max))
        kev = self.k_e * actuator_velocity
        with np.errstate(divide='ignore', invalid='ignore'):
            lo = np.maximum(lo, (self.f_min + kev) / self.k_v)
            hi = np.minimum(hi, (self.f_max + kev) / self.k_v)
        hi = np.maximum(hi, lo)
        return lo, hi


class VoltageLimit:
    """Bus-voltage limit of the AK drives in current mode.

    The drive can only hold current i while |R*i + back-EMF| <= v_bus. The model's actuator gear
    is ratio*Kt (and Ke = Kt in SI units), so actuator_velocity is the back-EMF in volts.
    """

    def __init__(self, node):
        self.v_bus = node.declare_parameter('v_bus', 24.0)
        self.R = node.declare_parameter('motor_resistance', 2.2)

    def bounds(self, actuator_velocity):
        return ((-self.v_bus - actuator_velocity) / self.R,
                (self.v_bus - actuator_velocity) / self.R)

    def clip(self, current, actuator_velocity):
        return np.clip(current, *self.bounds(actuator_velocity))


def load_tendon_friction(node, model):
    friction = TendonFriction(
        model, node.declare_parameter('tendon_friction_mu', 0.0),
        node.declare_parameter('tendon_friction_velocity_eps', 1e-4),
    )
    return friction if friction.enabled else None


def forward_actuation(model, data, friction=None):
    """Refresh dynamics and return the input moment, including distributed sliding if enabled."""
    mujoco.mj_forward(model, data)
    nominal = actuator_moment(model, data)
    if friction is None:
        return nominal
    effective = friction.moment(data, nominal)
    applied = data.qfrc_applied.copy()
    try:
        data.qfrc_applied[:] += friction.correction(data, nominal, effective)
        mujoco.mj_forward(model, data)
    finally:
        data.qfrc_applied[:] = applied
    return effective


def step_current(model, data, current, n, vlimit, friction=None):
    """Advance n steps; dcmotor drives apply their own bus limit, current sources use vlimit."""
    if model.nu and model.actuator_dyntype[0] == mujoco.mjtDyn.mjDYN_DCMOTOR:
        if friction is not None:
            raise ValueError('Distributed capstan friction requires drive_model=current')
        data.ctrl[:] = current
        mujoco.mj_step(model, data, n)
        return
    for _ in range(n):
        if friction is not None:
            mujoco.mj_step1(model, data)
        data.ctrl[:] = vlimit.clip(current, data.actuator_velocity)
        if friction is None:
            mujoco.mj_step(model, data)
        else:
            mujoco.mj_fwdActuation(model, data)
            nominal = actuator_moment(model, data)
            effective = friction.moment(data, nominal)
            applied = data.qfrc_applied.copy()
            try:
                data.qfrc_applied[:] += friction.correction(data, nominal, effective)
                mujoco.mj_step2(model, data)
            finally:
                data.qfrc_applied[:] = applied


def actuator_moment(model, data):
    moment = np.zeros((model.nu, model.nv))
    mujoco.mju_sparse2dense(moment, data.actuator_moment, data.moment_rownnz,
                            data.moment_rowadr, data.moment_colind)
    return moment


def command_to_u(msg, motor_ids):
    if list(msg['motor_ids']) == list(motor_ids):
        return np.asarray(msg['u'], dtype=float).copy()
    id_to_u = dict(zip(msg['motor_ids'], msg['u']))
    return np.array([id_to_u.get(motor_id, 0.0) for motor_id in motor_ids], dtype=float)
 