"""Sends motor-current commands to the AK motors and publishes motor feedback."""

import math
import signal
import time
import threading

import numpy as np

from spirob_zmq.common import MOTOR_COMMAND, MOTOR_STATE, TRUE_STATE, ActuatorLaw, command_to_u, load_model
from spirob_zmq.core import Node, run_node
from spirob_zmq.velocity_feedback import (
    DIAGNOSTICS, VelocityFeedback, control_mode, positive_parameter, reference_source,
)


class HardwareNode(Node):
    def __init__(self, params=None):
        super().__init__('hardware_node', params)

        # Motor ids in the same order u_ctrl
        self.motor_ids = list(self.declare_parameter('motor_ids', [10, 1, 2]))

        # CAN bus settings
        self.channel = self.declare_parameter('channel', 'PCAN_USBBUS1')
        self.bitrate = self.declare_parameter('bitrate', 1_000_000)

        # Motor parameters
        self.k_t = self.declare_parameter('k_t', 0.127)             # N m / A, before the motor's gearbox
        self.gear = self.declare_parameter('gear', 10.0)            # motor's internal gearbox
        self.pole_pairs = self.declare_parameter('pole_pairs', 14)  # for ERPM -> rad/s
        self.r_spool = self.declare_parameter('r_spool', 0.04)
        self.current_rated = self.declare_parameter('current_rated', 1.9)
        self.max_current = self.declare_parameter('max_current', self.current_rated)

        model = load_model(self, drive_model='current')
        self.law = ActuatorLaw(model)
        # The model's actuators are current sources: gear = gearbox / r_spool * k_t, ctrl in amps
        gear_model = model.actuator_gear[:, 0]
        expected = self.gear / self.r_spool * self.k_t
        if not np.allclose(gear_model, expected, rtol=1e-3):
            raise ValueError(f'model actuator gear {gear_model} != gear / r_spool * k_t = {expected:.4f}; '
                             'model and hardware parameters disagree')
        u_min, u_max = self.declare_parameter('u_min'), self.declare_parameter('u_max')
        self.u_min = self.law.u_min if u_min is None else np.full(model.nu, float(u_min))
        self.u_max = self.law.u_max if u_max is None else np.full(model.nu, float(u_max))
        self.motor_control_mode = control_mode(self)
        self.velocity_feedback = None
        self._velocity_states = {}
        self._feedback_error = None
        self._velocity_fault = None
        self._last_velocity_command = None
        self._communication_errors = (OSError,)
        if self.motor_control_mode == 'qp_velocity_host':
            self.velocity_feedback = VelocityFeedback(self, model)
            self.velocity_reference_source = reference_source(self)
            if not np.allclose(self.velocity_feedback.kt, self.k_t * self.gear, rtol=1e-3):
                raise ValueError('Output Kt disagrees with existing hardware k_t * gear')
            self.feedback_timeout_s = positive_parameter(self, 'feedback_timeout_s', 0.1)
            self.command_timeout_s = positive_parameter(self, 'command_timeout_s', 0.1)
            self.state_timeout_s = positive_parameter(self, 'state_timeout_s', 0.1)
            max_current = positive_parameter(self, 'max_current', self.current_rated)
            self.u_min = np.maximum(np.maximum(self.u_min, self.law.u_min), -max_current)
            self.u_max = np.minimum(np.minimum(self.u_max, self.law.u_max), max_current)
            if (not np.isfinite([self.u_min, self.u_max]).all()
                    or np.any(self.u_min > self.u_max)):
                raise ValueError('Invalid combined current bounds')
            self.diagnostics_pub = self.create_publisher(DIAGNOSTICS)

        # Feedback publish rate (CAN status frames are at 1000 Hz)
        self.rate_hz = self.declare_parameter('rate_hz', 1000.0)
        self.dry_run = self.declare_parameter('dry_run', True)
        self.cmd_u = None
        self.qp_current = np.zeros(len(self.motor_ids))

        # Current [A] held on every motor from startup until the first command, to take up tendon slack
        self.pretension_current = self.declare_parameter('pretension_current', 0.0)
        if self.velocity_feedback is not None and self.pretension_current != 0:
            raise ValueError('qp_velocity_host requires pretension_current=0 until feedback is valid')

        # Publisher for per-motor state
        self.state_pub = self.create_publisher(MOTOR_STATE)

        # Subscriber for ctrl commands
        self.create_subscription(MOTOR_COMMAND, self._on_command)
        # Dry run: report the simulated plant's motor angles (virtual_measurement_node), else 0
        self.sim_position = np.zeros(len(self.motor_ids))
        self.sim_velocity = np.zeros(len(self.motor_ids))
        self.sim_feedback_stamp = None
        if self.dry_run:
            self.create_subscription(TRUE_STATE, self._on_true_state, latest_only=True)

        # Open the motor controller (servo/current mode)
        self.controller = None
        self.commanded_current = np.zeros(len(self.motor_ids))
        if not self.dry_run:
            # Imported lazily so dry runs don't need python-can installed
            from motor_control.ak_motor.motor_can import AKController
            from can import CanError
            self._communication_errors = (OSError, CanError)
            self.controller = AKController.make_servo(
                motor_ids=self.motor_ids,
                channel=self.channel,
                bitrate=self.bitrate,
            )
            self.controller.open()
        else:
            self.get_logger().warn('hardware_node running in dry_run mode -- no CAN bus opened')

        self._fb_lock = threading.Lock()
        self._latest_fb = [None] * len(self.motor_ids)
        self._reader = None
        if self.controller is not None:
            self._reader = threading.Thread(target=self._feedback_loop, daemon=True)
            self._reader.start()
            self.timer = self.create_timer(1.0 / self.rate_hz, self._publish_feedback)
        if self.pretension_current != 0.0:
            self.pretension_timer = self.create_timer(0.02, self._hold_pretension)
        if self.velocity_feedback is not None:
            self.create_timer(1.0 / self.rate_hz, self._velocity_watchdog)

    def _on_command(self, msg):
        if self.velocity_feedback is not None:
            self._on_velocity_command(msg)
            return
        if msg.get('control_mode', 'qp_current') != 'qp_current':
            raise ValueError('Velocity command received by nominal hardware_node; configure both nodes')
        self.cmd_u = command_to_u(msg, self.motor_ids)
        self._send(self.ctrl_to_current(self.cmd_u))

    def _on_true_state(self, msg):
        if self.velocity_feedback is not None:
            try:
                self.sim_position = self.velocity_feedback.ordered(
                    msg['motor_ids'], msg['motor_position'])
                self.sim_velocity = self.velocity_feedback.ordered(
                    msg['motor_ids'], msg['motor_velocity'])
                self.sim_feedback_stamp = float(msg['published_at'])
                if not math.isfinite(self.sim_feedback_stamp):
                    raise ValueError('Invalid simulated feedback timestamp')
            except (KeyError, TypeError, ValueError) as exc:
                self._stop_velocity(f'Invalid simulated feedback: {exc}')
                return
            self._send(self.commanded_current)
            return
        if 'motor_position' in msg:
            self.sim_position = command_to_u({'motor_ids': msg['motor_ids'], 'u': msg['motor_position']},
                                             self.motor_ids)

    def _hold_pretension(self):
        if self.cmd_u is None:
            self._send(self.ctrl_to_current(np.full(len(self.motor_ids), self.pretension_current)))

    def _send(self, currents):
        self.commanded_current = currents.copy()
        if self.dry_run:
            host = getattr(self, 'velocity_feedback', None) is not None
            if host and self.sim_feedback_stamp is None:
                return
            self._publish_states([{
                'position': float(self.sim_position[i]),
                'velocity': float(self.sim_velocity[i]) if host else 0.0,
                **({'stamp': self.sim_feedback_stamp,
                    'qp_current_a': float(self.qp_current[i])} if host else {}),
                'current': float(currents[i]),
                'commanded_current': float(currents[i]),
                'app_ctrl': float(currents[i]),
                'fault_code': 0,
            } for i in range(len(self.motor_ids))])
            return
        self.controller.set_current(currents.tolist())

    # No automatic back-EMF term: the AK drives regulate current themselves.
    # The opt-in velocity correction is applied separately in _on_velocity_command.
    def ctrl_to_current(self, u):
        u = np.clip(u, self.u_min, self.u_max)
        return np.clip(u, -self.max_current, self.max_current)

    def _feedback_loop(self):
        while self.ok():
            try:
                feedbacks = self.controller.get_feedback_all_motors(timeout=0.05)
            except getattr(self, '_communication_errors', (OSError,)) as exc:
                self._feedback_error = str(exc)
                self.get_logger().error(f'Motor feedback communication failed: {exc}')
                return
            with self._fb_lock:
                for i, fb in enumerate(feedbacks):
                    if fb is not None:
                        nominal = ({'qp_current_a': float(self.qp_current[i])}
                                   if getattr(self, 'velocity_feedback', None) is not None else {})
                        self._latest_fb[i] = dict(
                            fb, commanded_current=float(self.commanded_current[i]), **nominal)

    def _publish_feedback(self):
        with self._fb_lock:
            feedbacks = list(self._latest_fb)
            self._latest_fb = [None] * len(self.motor_ids)
        states = []
        for fb in feedbacks:
            if fb is None:
                states.append(None)
                continue
            # position in degrees, speed in ERPM
            speed = fb['speed'] / self.pole_pairs / self.gear * 2.0 * math.pi / 60.0
            states.append({
                'stamp': fb['received_at'],
                'position': math.radians(fb['position']),
                'velocity': speed,
                'current': fb['current'],
                'commanded_current': fb['commanded_current'],
                **({'qp_current_a': fb['qp_current_a']}
                   if getattr(self, 'velocity_feedback', None) is not None else {}),
                # The drive tracks the command within ~0.02 A; the command is the less noisy input
                'app_ctrl': fb['commanded_current'],
                'fault_code': fb['error_code'],
            })
        self._publish_states(states)

    def _publish_states(self, states):
        stamp = self.now()
        for motor_id, state in zip(self.motor_ids, states):
            if state is None:
                continue
            state.setdefault('stamp', stamp)
            state['motor_id'] = motor_id
            if getattr(self, 'velocity_feedback', None) is not None:
                state['control_mode'] = self.motor_control_mode
                self._velocity_states[motor_id] = dict(state)
            self.state_pub.publish(state)

    def _feedback_problem(self, now):
        if self._feedback_error is not None:
            return f'Feedback communication failed: {self._feedback_error}'
        for mid in self.motor_ids:
            state = self._velocity_states.get(mid)
            if state is None:
                return f'Missing encoder for motor {mid}'
            if (not np.isfinite([state['stamp'], state['velocity'], state['current']]).all()
                    or not 0 <= now - state['stamp'] <= self.feedback_timeout_s):
                return f'Invalid or stale encoder for motor {mid}'
            if state['fault_code']:
                return f'Motor {mid} fault {state["fault_code"]}'
        return None

    def _stop_velocity(self, reason):
        if self._velocity_fault is not None:
            return
        self._velocity_fault = reason
        self.get_logger().error(f'Velocity feedback stopped (restart required): {reason}')
        self.diagnostics_pub.publish({
            'stamp': self.now(), 'control_mode': self.motor_control_mode,
            'fault': reason, 'motor_ids': self.motor_ids,
        })
        # As in shutdown, zero current intentionally bypasses the nonzero pulling floor.
        self.qp_current = np.zeros(len(self.motor_ids))
        self._send(np.zeros(len(self.motor_ids)))

    def _velocity_watchdog(self):
        if self._velocity_fault is not None:
            return
        if self._feedback_error is not None:
            self._stop_velocity(f'Feedback communication failed: {self._feedback_error}')
        elif self._last_velocity_command is not None:
            now = self.now()
            problem = self._feedback_problem(now)
            if problem:
                self._stop_velocity(problem)
            elif now - self._last_velocity_command > self.command_timeout_s:
                self._stop_velocity('Stale motor command')
            elif now - self._state_published_at + self._measurement_age_s > self.state_timeout_s:
                self._stop_velocity('Stale estimated state')
            elif now - self._reference_wall_time > self.state_timeout_s:
                self._stop_velocity('Stale velocity reference')

    def _on_velocity_command(self, msg):
        if self._velocity_fault is not None:
            return
        started = time.perf_counter()
        now = self.now()
        try:
            if msg['control_mode'] != self.motor_control_mode:
                raise ValueError('Controller/hardware mode mismatch')
            command_stamp = float(msg['stamp'])
            state_stamp = float(msg['state_published_at'])
            measurement_age = float(msg['measurement_age_s'])
            if (not np.isfinite([command_stamp, state_stamp, measurement_age]).all()
                    or measurement_age < 0
                    or not 0 <= now - command_stamp <= self.command_timeout_s
                    or not 0 <= now - state_stamp + measurement_age <= self.state_timeout_s):
                raise ValueError('Stale command or estimated state')
            problem = self._feedback_problem(now)
            if problem:
                raise ValueError(problem)
            config = self.velocity_feedback
            # The EKF predicts with qp_current_a, so it must never see a current the motors cannot hold
            qp = np.clip(config.ordered(msg['motor_ids'], msg['u']), self.u_min, self.u_max)
            reference = config.ordered(msg['motor_ids'], msg['velocity_reference'])
            prediction = config.validate_prediction(
                msg['prediction'], msg['motor_ids'], self.velocity_reference_source,
                now, self.state_timeout_s)
            tendon_velocity = prediction['tendon_velocity_m_s']
            expected_reference, raw = config.speed_reference(tendon_velocity)
            if not np.allclose(reference, expected_reference, atol=1e-12, rtol=1e-12):
                raise ValueError('Controller/hardware tendon mapping or speed limits disagree')
            states = [self._velocity_states[mid] for mid in self.motor_ids]
            measured = np.array([s['velocity'] for s in states])
            sent, diagnostics = config.command(qp, reference, measured, self.u_min, self.u_max)
            prediction_timing = {key: float(prediction[key]) for key in
                                 ('prediction_duration_s', 'prediction_compute_s', 'outer_compute_s')}
            if (not np.isfinite(list(prediction_timing.values())).all()
                    or any(value < 0 for value in prediction_timing.values())):
                raise ValueError('Invalid prediction timing')
        except (KeyError, TypeError, ValueError) as exc:
            self._stop_velocity(str(exc))
            return
        self.cmd_u = qp
        self.qp_current = qp.copy()
        self._last_velocity_command = command_stamp
        self._state_published_at, self._measurement_age_s = state_stamp, measurement_age
        self._reference_wall_time = prediction['reference_wall_time']
        self._send(sent)
        self.diagnostics_pub.publish({
            'stamp': now, 'control_mode': self.motor_control_mode,
            'measurement_source': 'simulated' if self.dry_run else 'servo_can',
            'motor_ids': self.motor_ids, 'tendon_names': config.tendon_names,
            **diagnostics, **prediction_timing,
            'reference_source': prediction['reference_source'],
            'reference_stamp': prediction['reference_stamp'],
            'reference_wall_time': prediction['reference_wall_time'],
            'reference_age_s': now - prediction['reference_wall_time'],
            'prediction_steps': prediction['prediction_steps'],
            'prediction_input_current_a': prediction['prediction_input_current_a'],
            'prediction_input_kind': prediction['prediction_input_kind'],
            'reference_extract_compute_s': prediction['reference_extract_compute_s'],
            'tendon_velocity_m_s': tendon_velocity,
            'unclipped_speed_reference_rad_s': raw,
            'speed_saturated': raw != reference,
            'measured_current_a': [s['current'] for s in states],
            'measurement_age_s': [now - s['stamp'] for s in states],
            'state_age_s': now - state_stamp + measurement_age,
            'command_age_s': now - command_stamp,
            'host_feedback_compute_s': time.perf_counter() - started,
        })

    def destroy_node(self):
        # Further Ctrl+C must not abort the motor shutdown.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        self.shutdown()
        if self._reader is not None:
            self._reader.join(timeout=0.2)  # stop feedback reads using the bus
        if self.controller is not None:
            try:
                self.controller.set_current(0.0)
                self.controller.disable(self.controller.motors)
                time.sleep(0.05)  # let TX queue flush before closing the bus
            except BaseException as exc:
                self.get_logger().warn(f'Error while disabling motors: {exc}')
            finally:
                try:
                    self.controller.close()
                except BaseException as exc:
                    self.get_logger().warn(f'Error while closing bus: {exc}')
        super().destroy_node()


def main(argv=None):
    run_node(HardwareNode, argv)


if __name__ == '__main__':
    main()
