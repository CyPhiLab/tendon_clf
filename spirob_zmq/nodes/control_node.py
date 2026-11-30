"""ID-CLF-QP controller."""

import ctypes
import time

import daqp
import mujoco
import numpy as np
from scipy import linalg

from spirob_zmq.common import (MOTOR_COMMAND, ROBOT_STATE, SITE_MEASUREMENT, TRACKING_STATE, TARGET_STATE,
                               ActuatorLaw, VoltageLimit, forward_actuation,
                               load_model, load_tendon_friction)
from spirob_zmq.core import Node, run_node
from spirob_zmq.velocity_feedback import (
    DIAGNOSTICS, TendonPredictor, VelocityFeedback, control_mode, positive_parameter,
    reference_source, restore_snapshot,
)


class ControlNode(Node):
    def __init__(self, params=None):
        super().__init__('control_node', params)
        self.model = load_model(self, drive_model='current')
        self.data = mujoco.MjData(self.model)
        self.law = ActuatorLaw(self.model)
        self.vlimit = VoltageLimit(self)
        self.tendon_friction = load_tendon_friction(self, self.model)

        # CLF invariants
        self.task_dim = self.declare_parameter('task_dim', 3)
        m = self.task_dim
        self.F = np.zeros((2 * m, 2 * m))
        self.F[:m, m:] = np.eye(m)
        self.G = np.zeros((2 * m, m))
        self.G[m:, :] = np.eye(m)
        self.e = self.declare_parameter('e', 0.1)
        scale = linalg.block_diag(np.eye(m) / self.e, np.eye(m))
        self.Pe = scale.T @ linalg.solve_continuous_are(self.F, self.G, np.eye(2 * m), np.eye(m)) @ scale
        self.PeG = self.Pe @ self.G
        self.FTPe_PeF = self.F.T @ self.Pe + self.Pe @ self.F
        self.beta = float(self.declare_parameter('beta', 1000.0))
        if not np.isfinite(self.beta) or self.beta < 0:
            raise ValueError('beta must be finite and nonnegative')

        # Control gains
        self.K = self.declare_parameter('K', 200.0)
        self.Kd = 2.0 * np.sqrt(self.K)
        self.task_weight = self.declare_parameter('task_weight', 1.0)
        self.reg_qdd = self.declare_parameter('reg_qdd', 2.0)
        self.reg_u = self.declare_parameter('reg_u', 24.2)
        self.reg_dl = self.declare_parameter('reg_dl', 1000.0)

        self.pinv_rcond = self.declare_parameter('pinv_rcond')
        self.include_constraint_forces = self.declare_parameter('include_constraint_forces', False)

        # Motor current bounds [A]; None uses the model's ctrlrange
        self.u_min = self.declare_parameter('u_min')
        self.u_max = self.declare_parameter('u_max')
        if self.tendon_friction is not None and (
                self.u_min is not None and self.u_min > 0
                or np.any(self.law.u_min > 0)):
            raise ValueError('Capstan control requires a nonpositive current lower bound')

        # Motor ids, in the same order as the u vector
        self.motor_ids = self.declare_parameter('motor_ids', [10, 1, 2])

        # Control loop rate
        self.rate_hz = self.declare_parameter('rate_hz', 200.0)
        self.motor_control_mode = control_mode(self)
        self.predictor = None
        self.velocity_feedback = None
        if self.motor_control_mode == 'qp_velocity_host':
            self.velocity_diagnostics_pub = self.create_publisher(DIAGNOSTICS)
            self.velocity_feedback = VelocityFeedback(self, self.model)
            self.velocity_reference_source = reference_source(self)
            self.state_timeout_s = positive_parameter(self, 'state_timeout_s', 0.1)
            self.prediction_budget_s = positive_parameter(
                self, 'prediction_budget_s', 1.0 / self.rate_hz)
            if self.prediction_budget_s > 1.0 / self.rate_hz:
                raise ValueError('prediction_budget_s must not exceed the outer control period')
            if self.velocity_reference_source == 'qp_rollout':
                self.predictor = TendonPredictor(
                    self.model, self.velocity_feedback, 1.0 / self.rate_hz,
                    self.vlimit, self.tendon_friction)
                self.get_logger().info(
                    f'Host velocity feedback: prediction {self.predictor.steps} steps, '
                    f'{self.predictor.duration:.6f} s; budget {self.prediction_budget_s:.6f} s')
            else:
                self.get_logger().info('Host velocity feedback: reusing EKF pre-correction velocity; '
                                       'no additional rollout')

        # Fixed task-space target
        self.target_pos = np.array(self.declare_parameter('target_pos'), dtype=float)
        self.tracking = self.declare_parameter('tracking', 'setpoint')
        self.omega = float(self.declare_parameter('omega', 1.0))
        if self.tracking not in ('setpoint', 'trajectory', 'four_point', 'polygon', 'polygon_sequence'):
            raise ValueError(
                'tracking must be setpoint, trajectory, four_point, polygon or polygon_sequence')
        if self.beta > 0 and self.tracking == 'trajectory':
            raise ValueError('the joint-kinetic-energy CLF requires a stationary target; '
                             'set control_node.beta=0 for trajectory tracking')
        if not np.isfinite(self.omega):
            raise ValueError('omega must be finite')
        self.speed = float(self.declare_parameter('speed', 0.005))
        if self.tracking in ('polygon', 'polygon_sequence'):
            self.polygon_points = np.array([[0.0, 0.25, 0.125], [0.05, 0.225, 0.15],
                                            [0.0, 0.2, 0.175], [-0.05, 0.225, 0.15]])
        if self.tracking == 'polygon':
            if not np.isfinite(self.speed) or self.speed <= 0:
                raise ValueError('polygon speed must be finite and positive')
            edges = np.roll(self.polygon_points, -1, axis=0) - self.polygon_points
            self.polygon_edge_times = np.linalg.norm(edges, axis=1) / self.speed
            self.polygon_velocities = edges / self.polygon_edge_times[:, None]
        self.polygon_sequence_hold_s = float(
            self.declare_parameter('polygon_sequence_hold_s', 10.0))
        if self.tracking == 'polygon_sequence' and (
            not np.isfinite(self.polygon_sequence_hold_s) or self.polygon_sequence_hold_s <= 0
        ):
            raise ValueError('polygon_sequence_hold_s must be finite and positive')
        self.four_point_hold_s = float(self.declare_parameter('four_point_hold_s', 10.0))
        if self.tracking == 'four_point' and (
            not np.isfinite(self.four_point_hold_s) or self.four_point_hold_s <= 0
        ):
            raise ValueError('four_point_hold_s must be finite and positive')
        if self.tracking in ('trajectory', 'four_point', 'polygon', 'polygon_sequence') and self.task_dim != 3:
            raise ValueError(f'{self.tracking} tracking requires task_dim=3')
        if self.tracking == 'setpoint' and (
            self.target_pos.shape != (3,) or not np.isfinite(self.target_pos).all()
        ):
            raise ValueError('target_pos must contain three finite coordinates')
        self.trajectory_start_stamp = None

        # Name of the end-effector site in the MuJoCo model
        self.site_name = self.declare_parameter('site_name', 'ee')
        self.site_id = self.model.site(self.site_name).id
        self.measurement_site_names = list(self.declare_parameter('site_names', []))
        self.tracking_pub = self.create_publisher(TRACKING_STATE)
        self.target_pub = self.create_publisher(TARGET_STATE)

        nv, nu = self.model.nv, self.model.nu
        self._jac6 = np.zeros((6, nv))
        self._jdot6 = np.zeros((6, nv))
        self._M = np.zeros((nv, nv))
        self._H = np.zeros((nv + 1, nv + 1))
        self._H[nv, nv] = 2.0 * self.reg_dl
        self._g = np.zeros(nv + 1)
        self._A = np.zeros((1 + 2 * nu, nv + 1))
        self._A[0, nv] = -1.0
        self._b = np.zeros(1 + 2 * nu)
        self._blower = np.full(1 + 2 * nu, -1e30)
        self._sense = np.zeros(1 + 2 * nu, dtype=ctypes.c_int)

        self.last_u = np.ones(nu) * (-0.1) 
        self.solve_times = []

        # Set once a valid RobotState has been received
        self.have_state = False
        self.start_delay_s = self.declare_parameter('start_delay_s', 2.0)
        self.start_time = None

        # Subscribe to the fused state from state_estimation_node
        self.create_subscription(ROBOT_STATE, self._on_state, latest_only=True)
        self.create_subscription(SITE_MEASUREMENT, self._on_measurement)

        # Create publisher for MotorCommand
        self.cmd_pub = self.create_publisher(MOTOR_COMMAND)

        # Create a timer that runs the controller and publishes commands
        self.timer = self.create_timer(1.0 / self.rate_hz, self._tick)


    def _reference(self, stamp):
        if self.tracking == 'setpoint':
            return self.target_pos.copy(), np.zeros(3), np.zeros(3)
        elapsed = (0.0 if self.trajectory_start_stamp is None
                   else max(0.0, stamp - self.trajectory_start_stamp))
        if self.tracking == 'polygon':
            for edge_index in range(8):
                point_index = edge_index % 4
                point = self.polygon_points[point_index]
                if elapsed < 5.0:
                    return point.copy(), np.zeros(3), np.zeros(3)
                elapsed -= 5.0
                edge_time = self.polygon_edge_times[point_index]
                if elapsed < edge_time:
                    velocity = self.polygon_velocities[point_index]
                    return point + elapsed * velocity, velocity.copy(), np.zeros(3)
                elapsed -= edge_time
            return self.polygon_points[0].copy(), np.zeros(3), np.zeros(3)
        if self.tracking == 'polygon_sequence':
            point_index = int(elapsed // self.polygon_sequence_hold_s) % len(self.polygon_points)
            return self.polygon_points[point_index].copy(), np.zeros(3), np.zeros(3)
        phase = self.omega * elapsed
        if self.tracking == 'four_point':
            phase = (int(elapsed // self.four_point_hold_s) % 4) * np.pi / 2
        position = np.array([0.0, 0.225 - 0.025 * np.cos(phase), 0.15 - 0.025 * np.sin(phase)])
        if (self.tracking == 'four_point' or self.trajectory_start_stamp is None
                or stamp < self.trajectory_start_stamp):
            return position, np.zeros(3), np.zeros(3)
        velocity = self.omega * np.array([0.0, 0.025 * np.sin(phase), -0.025 * np.cos(phase)])
        acceleration = self.omega ** 2 * np.array([0.0, 0.025 * np.cos(phase), 0.025 * np.sin(phase)])
        return position, velocity, acceleration

    def _on_state(self, msg):
        if not msg['is_valid']:
            if self.velocity_feedback is not None:
                self.have_state = False
                self.get_logger().warn('Invalid estimated state -- withholding motor command',
                                       throttle_duration_sec=1.0)
            return
        if self.velocity_feedback is not None:
            try:
                published = float(msg['published_at'])
                age = float(msg['measurement_age_s'])
                if not np.isfinite([published, age, float(msg['stamp'])]).all() or age < 0:
                    raise ValueError('Invalid state freshness metadata')
                restore_snapshot(self.model, self.data, msg['prediction_state'])
                if self.velocity_reference_source == 'ekf_prior':
                    prior = msg['velocity_prediction']
                    if prior is None:
                        self.have_state = False
                        self.get_logger().info('Waiting for a positive-step EKF velocity prediction',
                                               throttle_duration_sec=1.0)
                        return
                    self.ekf_velocity_prediction = self.velocity_feedback.validate_prediction(
                        prior, prior['motor_ids'], 'ekf_prior', self.now(), self.state_timeout_s)
                    if self.ekf_velocity_prediction['reference_stamp'] != float(msg['stamp']):
                        raise ValueError('EKF velocity reference does not match the state timestamp')
            except (KeyError, TypeError, ValueError) as exc:
                self.have_state = False
                self.get_logger().error(f'Prediction state rejected: {exc}')
                return
            self.state_published_at = published
            self.measurement_age_s = age
        self.state_stamp = float(msg['stamp'])
        self.state_received_time = self.now()
        if self.start_time is None:
            self.start_time = self.state_received_time
            self.trajectory_start_stamp = self.state_stamp + self.start_delay_s
        if self.velocity_feedback is None:
            self.data.qpos[:] = msg['q']
            self.data.qvel[:] = msg['dq']
        self.have_state = True
        mujoco.mj_kinematics(self.model, self.data)
        self._publish_tracking(msg['stamp'], self.data.site_xpos[self.site_id], 'estimated')

    def _on_measurement(self, msg):
        names = msg.get('site_names', self.measurement_site_names)
        if self.site_name not in names:
            self.get_logger().warn(
                f'Tracked site {self.site_name!r} is absent from marker measurements',
                throttle_duration_sec=2.0)
            return
        positions = np.asarray(msg['data'], dtype=float)
        if positions.size != 3 * len(names):
            self.get_logger().warn('Invalid marker measurement size for tracking log')
            return
        point = positions.reshape(-1, 3)[names.index(self.site_name)]
        self._publish_tracking(msg['stamp'], point, msg.get('source', 'measured'))

    def _publish_tracking(self, stamp, point, source):
        target, _, _ = self._reference(stamp)
        valid = bool(np.isfinite(point).all())
        position = point.tolist() if valid else [None, None, None]
        error = (point - target).tolist() if valid else [None, None, None]
        if not valid:
            self.get_logger().warn(
                f'Non-finite {source} position for tracked site {self.site_name!r}',
                throttle_duration_sec=2.0)
        self.tracking_pub.publish({
            'stamp': stamp,
            'site_name': self.site_name,
            'source': source,
            'frame': 'mujoco',
            'position_m': position,
            'target_m': target.tolist(),
            'error_m': error,
            'error_norm_m': float(np.linalg.norm(point - target)) if valid else None,
            'is_valid': valid,
        })

    def _tick(self):
        tick_started = time.perf_counter()
        if not self.have_state:
            return
        now = self.now()
        if self.velocity_feedback is not None:
            state_age = self.measurement_age_s + now - self.state_published_at
            if not 0 <= state_age <= self.state_timeout_s:
                self.get_logger().error('Stale prediction state -- withholding motor command',
                                        throttle_duration_sec=1.0)
                return
        stamp = self.state_stamp + now - self.state_received_time
        target, target_velocity, target_acceleration = self._reference(stamp)
        self.target_pub.publish({
            'stamp': stamp,
            'site_name': self.site_name,
            'frame': 'mujoco',
            'position_m': target.tolist(),
            'velocity_m_s': target_velocity.tolist(),
            'acceleration_m_s2': target_acceleration.tolist(),
        })
        if now - self.start_time < self.start_delay_s:
            return

        model, data = self.model, self.data
        nv, m = model.nv, self.task_dim

        # Refresh kinematics/dynamics at the current estimated state
        data.ctrl[:] = self.last_u
        moment = forward_actuation(model, data, self.tendon_friction)

        # End-effector Jacobian and its time derivative
        point = data.site_xpos[self.site_id]
        mujoco.mj_jacSite(model, data, self._jac6[:3], self._jac6[3:], self.site_id)
        mujoco.mj_jacDot(model, data, self._jdot6[:3], self._jdot6[3:], point,
                         model.site_bodyid[self.site_id])
        J, dJ_dt = self._jac6[:m], self._jdot6[:m]

        # Mass matrix
        M = self._M
        mujoco.mj_fullM(model, data, M)

        act_vel = data.actuator_velocity
        B = moment.T * self.law.k_v
        pinv_B = (np.linalg.pinv(B) if self.pinv_rcond is None
                  else np.linalg.pinv(B, rcond=self.pinv_rcond))
        h = data.qfrc_bias - data.qfrc_passive
        if self.include_constraint_forces:
            h = h - data.qfrc_constraint
        P = pinv_B @ M
        p = pinv_B @ h

        # Task-space error (twist)
        dq = data.qvel
        twist = np.zeros(m)
        twist[:3] = target - point
        Jdq = J @ dq
        reference_velocity = np.zeros(m)
        reference_acceleration = np.zeros(m)
        reference_velocity[:3] = target_velocity
        reference_acceleration[:3] = target_acceleration
        velocity_error = Jdq - reference_velocity
        # PD task-acceleration reference, as controllers.base.pd_acceleration_reference:
        # a_d + Kp (x_d - x) + Kd (v_d - v)
        mu_des = reference_acceleration + self.K * twist - self.Kd * velocity_error
        task_const = dJ_dt @ dq - mu_des

        # Task-space CLF and its derivative.
        eta = np.concatenate((-twist, velocity_error))
        task_V = float(eta @ self.Pe @ eta)
        eta_T_PeG = eta @ self.PeG
        clf_a = 2.0 * eta_T_PeG @ J
        clf_const = float(eta @ self.FTPe_PeF @ eta
                  + 2.0 * eta_T_PeG @ (dJ_dt @ dq - reference_acceleration))

        # Augment the CLF with joint kinetic energy. The kinetic-energy rate is
        # dq' (B u + qfrc_passive + qfrc_constraint - grad(U)); substitute the
        # current command u = P qdd + p into the CLF row below.
        kinetic_energy = 0.5 * float(dq @ M @ dq)
        V = task_V + self.beta * kinetic_energy
        if self.beta > 0.0:
            passive = data.qfrc_passive.copy()
            constraint = data.qfrc_constraint.copy()
            qvel = data.qvel.copy()
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            gravity_gradient = data.qfrc_bias.copy()
            data.qvel[:] = qvel
            mujoco.mj_forward(model, data)

            clf_a += self.beta * (dq @ B @ P)
            clf_const += self.beta * float(
                dq @ (B @ p + passive + constraint - gravity_gradient))

        # Current bounds: ctrlrange / u_min / u_max, intersected with what the 24 V bus can drive
        lb, ub = self.law.ctrl_bounds(self.u_min, self.u_max, act_vel)
        v_lo, v_hi = self.vlimit.bounds(act_vel)
        lb = np.maximum(lb, v_lo)
        ub = np.maximum(np.minimum(ub, v_hi), lb)
        if self.tendon_friction is not None:
            if np.any(lb > 0):
                raise ValueError('Voltage limits require positive current outside the taut capstan model')
            ub = np.minimum(ub, 0.0)

        # QP in z = [qdd; dl]: min 1/2 z'Hz + g'z  s.t.  A z <= b
        H, g, A, b = self._H, self._g, self._A, self._b
        H[:nv, :nv] = 2.0 * (self.task_weight * J.T @ J + self.reg_u * P.T @ P)
        H[np.arange(nv), np.arange(nv)] += 2.0 * self.reg_qdd
        g[:nv] = 2.0 * (self.task_weight * J.T @ task_const
                   + self.reg_u * P.T @ p)

        nu = model.nu
        A[0, :nv] = clf_a
        A[1:1 + nu, :nv] = P
        A[1 + nu:1 + 2 * nu, :nv] = -P
        b[0] = -V / self.e - clf_const
        b[1:1 + nu] = ub - p
        b[1 + nu:1 + 2 * nu] = p - lb

        t_start = time.perf_counter()
        z, _, exitflag, _ = daqp.solve(H, g, A, b, self._blower, self._sense)
        t_solve = time.perf_counter() - t_start
        self.solve_times.append(t_solve)
        self.get_logger().debug(f'QP = {t_solve*1e6:.0f} us  V={V:.4g}  |e|={np.linalg.norm(twist[:3]):.4f}')

        if exitflag < 1:
            self.get_logger().warn(f'QP failed (DAQP exitflag {exitflag}) -- skipping this tick',
                                   throttle_duration_sec=1.0)
            return

        u_ctrl = np.clip(P @ z[:nv] + p, lb, ub)

        # Publish the motor command to hardware_node
        command = {
            'stamp': self.now(),
            'motor_ids': list(self.motor_ids),
            'u': u_ctrl,
        }
        if self.velocity_feedback is not None:
            try:
                if self.predictor is not None:
                    reference, diagnostics = self.predictor.predict(data, u_ctrl)
                    diagnostics.update(
                        reference_source='qp_rollout',
                        reference_stamp=self.state_stamp + self.predictor.duration,
                        reference_wall_time=self.state_published_at - self.measurement_age_s,
                        tendon_names=list(self.velocity_feedback.tendon_names),
                        prediction_input_current_a=u_ctrl.copy(), prediction_input_kind='qp_nominal',
                        reference_extract_compute_s=0.0)
                else:
                    diagnostics = self.velocity_feedback.validate_prediction(
                        self.ekf_velocity_prediction, self.motor_ids, 'ekf_prior',
                        self.now(), self.state_timeout_s)
                    reference, raw = self.velocity_feedback.speed_reference(
                        diagnostics['tendon_velocity_m_s'])
                    diagnostics.update(unclipped_speed_reference_rad_s=raw,
                                       speed_saturated=raw != reference)
            except ValueError as exc:
                self.get_logger().error(f'Prediction failed -- withholding motor command: {exc}')
                self.velocity_diagnostics_pub.publish({
                    'stamp': self.now(), 'motor_ids': list(self.motor_ids),
                    'control_mode': self.motor_control_mode, 'fault': str(exc),
                })
                return
            elapsed = time.perf_counter() - tick_started
            diagnostics['outer_compute_s'] = elapsed
            if elapsed > self.prediction_budget_s:
                self.velocity_diagnostics_pub.publish({
                    'stamp': self.now(), 'motor_ids': list(self.motor_ids),
                    'control_mode': self.motor_control_mode,
                    'fault': 'QP + prediction exceeded timing budget',
                    'qp_current_a': u_ctrl,
                    'feedforward_torque_nm': self.velocity_feedback.kt * u_ctrl,
                    'speed_reference_rad_s': reference,
                    'budget_s': self.prediction_budget_s, **diagnostics,
                })
                self.get_logger().error(
                    'QP + prediction exceeded timing budget -- withholding motor command',
                    throttle_duration_sec=1.0)
                return
            command.update(
                control_mode=self.motor_control_mode, velocity_reference=reference,
                prediction=diagnostics, state_published_at=self.state_published_at,
                measurement_age_s=self.measurement_age_s,
            )
        self.cmd_pub.publish(command)
        self.last_u = u_ctrl


def main(argv=None):
    run_node(ControlNode, argv)


if __name__ == '__main__':
    main()
