# spirob_zmq

ZeroMQ version of the `ros/spirob_ros` nodes. Runs on Linux, macOS and Windows.

## Setup

```bash
cd spirob_zmq
git submodule update --init ../external/spirob_mujoco
pip install -r requirements.txt
```

## Run

```bash
cd ~/huy/tendon_clf
source spirob_zmq/.venv/bin/activate
python -m spirob_zmq.launch                   # simulated plant + EKF + controller + viewer
python -m spirob_zmq.launch --mode no_ekf     # controller on the true state
python -m spirob_zmq.launch --headless --duration 20
python -m spirob_zmq.launch -p control_node.target_pos=[-0.3,0.0,0.25] -p timing_report_s=5
```

`-p key=value` sets a parameter on every node, `-p node.key=value` on one node.
Defaults are in `robots.py`.

### Trajectory Tracking

```bash
python -m spirob_zmq.launch --mode no_ekf --tracking trajectory --omega 0.5
```

`--tracking setpoint` (the default) uses `target_pos`. `--tracking trajectory`
uses `x = 0`, `y = 0.25 - 0.025*cos(omega*t)`, `z = 0.125 - 0.025*sin(omega*t)`
in MuJoCo world coordinates, in meters. The path is a circle in the Y-Z plane
with a 25 mm radius, centered at `[0, 0.25, 0.125]` and starting at `[0, 0.225, 0.125]`.
`omega` is phase speed in rad/s
(default 1.0); negative values reverse direction and zero holds the starting
point. A revolution takes `2*pi/abs(omega)` seconds; linear speed is
`0.025*abs(omega)` m/s.

The phase starts after `control_node.start_delay_s` from the first valid state.
The initial point is displayed during that delay, but no motor commands are
sent by the controller until it ends. The reference includes analytic velocity
and acceleration; logs compare each measured position to the target at its
sample timestamp, and the viewer follows the published target. Trajectory mode
requires `task_dim=3` and does not require `target_pos`.

### Joint-kinetic-energy CLF

The set-point CLF can include the robot's joint kinetic energy:
`V = eta.T @ Pe @ eta + beta * 0.5 * dq.T @ M @ dq`. The controller includes
the corresponding kinetic-energy derivative in the CLF inequality, using the
MuJoCo passive and constraint forces and the gravity term. The SpiRob profile
sets `control_node.beta=1000`; set `-p control_node.beta=0` to recover the
task-space-only CLF. Positive beta is disallowed for continuous
`--tracking trajectory` references because the joint-velocity convergence term
is incompatible with a continuously moving target. Point-sequence modes hold
each target stationary between timed switches. This changes the CLF constraint
while leaving the existing QP objective unchanged.

These flags also apply to `--mode ekf` and `--mode real_ekf`. Test in simulation
before enabling hardware. Explicit `--tracking` and `--omega` flags override
the corresponding controller config and `-p` values.

### Two-lap polygon

```bash
OPENBLAS_NUM_THREADS=1 python -m spirob_zmq.launch \
  --mode no_ekf --tracking polygon --speed 0.005 --duration 160 \
  -p control_node.start_delay_s=5.0
```

`--tracking polygon` follows straight edges through these targets, in order:

1. `[0, 0.25, 0.125]`
2. `[0.05, 0.225, 0.15]`
3. `[0, 0.2, 0.175]`
4. `[-0.05, 0.225, 0.15]`
5. Return to point 1.

These original four points form a rhombus in the plane `y + z = 0.375`, not
a right-angled rectangle. The controller holds each point for 5 seconds before
departing, including the initial point and the return between laps. It completes
two laps, then holds point 1 indefinitely. Holds begin after
`control_node.start_delay_s` from the first valid state; the startup delay itself
does not send controller motor commands. Holds are timed, not conditional on
measured convergence or actual zero velocity.

`--speed` is the constant Cartesian speed along each edge, in m/s (default
0.005, or 5 mm/s), finite and strictly positive. Each edge is approximately
0.061237 m long. Position is linearly interpolated, velocity is constant along
each edge and zero during holds, and the acceleration reference is zero.
This mode requires `task_dim=3` and ignores `target_pos` and `omega`.
Explicit `--speed` overrides controller config and `-p speed=...` values.

Two laps including the eight pre-departure holds take
`40 + 8*sqrt(0.05^2 + 0.025^2 + 0.025^2)/speed` seconds, about 137.98 seconds
at `--speed 0.005`. Allow startup time, the startup delay, and at least 5 seconds
for the final hold in `--duration`; the launcher does not stop automatically at
lap completion. The example allows 160 seconds total.

Preview in `no_ekf` (no hardware node) before using `real_ekf` with established
hardware options. Motion starts and stops without a speed ramp, so the velocity
reference has a step at each boundary; the acceleration reference does not model
those instantaneous changes. Actual motion depends on tracking performance.
Tracking mode does not enable hardware or velocity feedback.

### Polygon vertex sequence

`--tracking polygon_sequence` cycles through the same four ordered vertices as
`--tracking polygon`, holding each target for 10 seconds by default:

1. `[0, 0.25, 0.125]`
2. `[0.05, 0.225, 0.15]`
3. `[0, 0.2, 0.175]`
4. `[-0.05, 0.225, 0.15]`

The sequence repeats from point 1. Set `control_node.polygon_sequence_hold_s`
to change the hold duration. The sequence starts after
`control_node.start_delay_s`; targets switch on time whether or not the robot
has reached the current point. Target velocity and acceleration are zero, so
these are discrete setpoint changes rather than interpolation along the edges.
This mode requires `task_dim=3` and ignores `target_pos`, `omega`, and `speed`.

### Four-point setpoint sequence

`--tracking four_point` selects four equally spaced points on the same Y-Z circle.
Each target is held for `four_point_hold_s` (default 10 seconds), then the sequence
repeats:

| Time after startup delay | Target `[x, y, z]` (m) |
| --- | --- |
| 0 to <10 s | `[0, 0.225, 0.125]` |
| 10 to <20 s | `[0, 0.25, 0.100]` |
| 20 to <30 s | `[0, 0.275, 0.125]` |
| 30 to <40 s | `[0, 0.25, 0.150]` |
| 40 s onward | Repeat from point 1 |

The first hold starts after `control_node.start_delay_s` from the first valid
state. Target velocity and acceleration are zero, including at switches: these
are discrete setpoint changes, not a continuous path or interpolated motion.
The timer switches targets even if the robot has not reached or stabilized at
the previous target. `target_pos` and `omega` do not affect this sequence.
This mode requires `task_dim=3`; setpoint and continuous trajectory modes remain
available. The viewer and tracking logs use the same timestamped reference.

Preview offline (no hardware node):

```bash
OPENBLAS_NUM_THREADS=1 python -m spirob_zmq.launch \
  --mode no_ekf --tracking four_point --duration 50 \
  -p control_node.start_delay_s=5.0 -p control_node.four_point_hold_s=10.0
```

For a supervised hardware run after checking the path, marker registration and
current limits, use `--mode real_ekf --tracking four_point` with your established
hardware options. Hardware actuation requires `-p hardware_node.dry_run=false`.
Tracking mode does not enable velocity feedback: that is still selected separately
by `motor_control_mode`. Duration includes startup; allow more than 40 seconds
plus startup to observe all four holds. Target jumps can cause abrupt commands;
preview first and retain an independent emergency stop.

The Spirob viewer starts side-on to show the curl in the Y-Z plane. Startup
angles can be overridden with `-p simulation_node.viewer_azimuth=0` and
`-p simulation_node.viewer_elevation=-20` (degrees). These are applied only
when the viewer opens; mouse rotation remains available during the run.
`viewer_pan_right=0.08` shifts the startup framing so the robot appears farther
right (world-space pan distance in meters). Override with
`-p simulation_node.viewer_pan_right=0` to disable the offset.
The configured `site_name` is shown in green in the viewer (the red sphere is
the target). Only the viewer's copy of the site appearance and visibility is
changed; the site's position and physics are unchanged. If overriding
`control_node.site_name` alone, also set `simulation_node.site_name` to match,
or use the shared `-p site_name=...` override for both.

The control input `u` (and `app_ctrl`) is the **motor current in amps**. The model's actuators are
ideal current sources (`<motor gear="31.75">`, the AK drives in current mode), with the 24 V bus
limit applied in code (`common.VoltageLimit`, `common.step_current`).

### Optional QP feedforward + motor-velocity feedback

`motor_control_mode=qp_current` is unchanged and remains the default.
`motor_control_mode=qp_velocity_host` retains the latest QP current as feedforward,
uses a model-derived motor-speed reference, and sends

```text
omega_ref = clip(sign * predicted_tendon_velocity / radius, -speed_limit, speed_limit)
tau_ff = kt_output * u_QP
tau_feedback = kd * (omega_ref - omega_measured)
u_requested = u_QP + tau_feedback / kt_output
u_sent = clip_and_quantize(u_requested, current_lower, current_upper)
```

This is proportional velocity feedback only: no integral state and no integrated
velocity reference. It executes **once per received QP command**, not at the
motor's internal control rate (nor at the 1000 Hz feedback-publishing rate).
The driver stays in servo/current mode; there is no additional native MIT gain.

`velocity_reference_source` selects how the reference is obtained:

- **`ekf_prior` (default):** reuse the estimator's existing rollout from the
  previous corrected state to the current marker timestamp, under the previously
  accepted **nominal QP current only**. Capture final tendon velocity **before** marker correction.
  The controller performs **no additional rollout**. This is observer-based
  feedback: the reference represents the response to the previous QP command,
  not the newly solved QP current. The velocity-feedback current is excluded
  from the prediction. This is a changed control law, not an equivalent optimization of the
  future-QP rollout.
- **`qp_rollout`:** retain the original implementation: after solving the new QP,
  predict one outer interval into the future from the corrected estimate, holding
  nominal QP current constant.

For `ekf_prior`, the reference updates at the successful EKF measurement-update
rate and is held between updates. Each host command still recalculates the
velocity error from the latest available encoder frame. A faster controller
does not make the reference newer. The first measurement has no elapsed
prediction interval; no feedback-mode command is sent until a positive-step
prior is available. There is no zero-reference or posterior-velocity fallback.

In `qp_velocity_host` mode, the EKF's dynamics and transition linearization use
`MOTOR_STATE.qp_current_a`, published separately by the hardware node after
accepting a command. The legacy internal variable `app_u` holds this nominal
model input in feedback mode; it no longer holds the total drive current.
Both `ekf_prior` and `qp_rollout` use this nominal-input estimator.
The first idle status and a latched stop report nominal input zero.
Every motor must supply fresh, finite nominal-current metadata; missing or
invalid metadata blocks new estimates rather than falling back to total current.

`MOTOR_STATE.app_ctrl` and `commanded_current` still represent the **total**
bounded motor current, and `current` remains the measured current (synthetic
in dry runs). The simulated physical plant and hardware replay continue using
total current; they are not reference generators. Normal `qp_current` mode
keeps the original EKF behavior of predicting with `app_ctrl`.

This is an explicit **friction-compensation modeling assumption**: the added
current is intended to offset unmodeled loss instead of becoming additional
modeled torque. It is not a claim that all correction current is dissipated.
If it under/over-compensates friction, or the total command saturates, the
nominal model can under/over-predict motion. Measurement updates still correct
the EKF. Real motion caused by feedback can therefore affect subsequent measured
states, but the correction current never directly enters the nominal dynamics.

#### Driver conventions and limitations

- The current interface accepts amperes, encoded as integer mA.
  Servo feedback position is already output-shaft degrees; speed is ERPM,
  converted by `speed / pole_pairs / gear * 2*pi/60`. Position does **not**
  receive another gearbox division.
- Existing hardware calibration is `k_t=0.127` N m/A before the 10:1 gearbox:
  **`kt_output_nm_a=1.27`**. Multiply by the gearbox only once.
  The current-source transmission gear is `1.27 / 0.04 = 31.75` N/A.
  The MIT driver's model-table Kt is a separate calibration and is not used here.
- Existing encoder/drive code defines negative rotation/current as winding in.
  Positive tendon-length rate therefore maps to positive motor speed: **sign +1**.
  This matches the positive MuJoCo tendon transmission. A positive-winds-in
  system requires sign -1 **and a matching model/current convention**.
  The code validates consistency; it cannot verify a physical rewiring or encoder
  reversal without a supervised hardware calibration.
- `send_mit_cmd` only encodes/clips the independent packet fields. Neither it
  nor `make_mit` establishes a verified asymmetric limit on the motor's
  **combined** feedforward and feedback torque. Native MIT feedback is therefore
  deliberately unavailable; selecting an unsupported mode raises an error.
  Enabling it later requires verified firmware total-current limits and
  motor-specific torque/speed calibration, not merely clipping `t_ff`.

#### Configuration and offline selection

Set the mode on **all nodes**, using shared launcher parameters. Initially all
`kd_nm_s_rad` gains in [robots.py](robots.py) are zero.
The `velocity_feedback_motors` list explicitly maps each motor ID to a tendon
name, `radius_m`, `sign`, `kt_output_nm_a`, `kd_nm_s_rad` (N m/(rad/s)), and
`speed_limit_rad_s`. Its entries can be reordered: lookup is by motor ID.
The default QP order is `[10, 1, 2]`, mapped to `tendon1`, `tendon2`, `tendon3`;
each radius is 0.04 m and each reference speed limit is 2 rad/s.
Startup checks each mapping against the actual actuator tendon transmission,
gear and existing hardware torque calibration. Speed limiting bounds the
**reference**, not the physical motor speed.

Other parameters:

| Parameter | Default | Meaning |
|---|---:|---|
| `velocity_reference_source` | `ekf_prior` | Reuse pre-correction EKF velocity, or select `qp_rollout` |
| `control_node.rate_hz` | 200 | QP/host-feedback rate; independent of the EKF reference-update rate |
| `prediction_budget_s` | outer period | Maximum controller computation time, including rollout when selected; cannot exceed the outer period |
| `state_timeout_s` | 0.1 | Maximum state and velocity-reference age, independently enforced |
| `feedback_timeout_s` | 0.1 | Maximum age of each motor encoder frame |
| `command_timeout_s` | 0.1 | Maximum age of the last QP command |
| `u_min`, `u_max`, `max_current` | existing bounds | Combined-current limits, intersected with model bounds and mA representability |

An explicitly **dry-run**, 200 Hz example using EKF reuse (no CAN connection):

```bash
OPENBLAS_NUM_THREADS=1 python -m spirob_zmq.launch --mode ekf --headless --duration 20 \
  -p motor_control_mode=qp_velocity_host -p control_node.rate_hz=200 \
  -p velocity_reference_source=ekf_prior \
  -p hardware_node.dry_run=true -p timing_report_s=5
```

For nonzero feedback, supply a JSON config with the complete
`velocity_feedback_motors` list copied from the profile, change its per-motor
`kd_nm_s_rad` values, and pass `--config path/to/config.json`. Apply the same
list to estimator, controller, hardware and virtual plant; do not add a second correction
in any other node. No nonzero hardware gain is prescribed by this experiment.
Return to nominal behavior with shared `-p motor_control_mode=qp_current`.
For comparison with the previous future-QP prediction, set shared
`-p velocity_reference_source=qp_rollout`. Source mismatches between estimator,
controller and hardware are rejected rather than silently substituting a reference.

Currently this mode requires `--mode ekf` (offline) or the corresponding
`real_ekf` graph, and **`drive_model=current` on every node**.
The independent motor-drive model's additional DOFs/LuGre activations cannot
be projected into the QP model without an explicit state mapping, so that
combination is rejected rather than silently dropping state. `no_ekf` is also
rejected because its plant consumes nominal QP currents directly and has no
hardware feedback stage.

#### Prediction, safety, and diagnostics

The estimator publishes a full MuJoCo `mjSTATE_INTEGRATION` snapshot (including
activations, warm start, applied forces, mocap/equality/plugin state where
present), plus wall-clock measurement-age metadata. The controller restores
the corrected state in its own process and solves the QP.
With `ekf_prior`, the estimator copies its already-predicted data into scratch
`MjData`, refreshes tendon kinematics/velocity there without calling `mj_step`,
and saves a copy before marker correction changes the state.
With `qp_rollout`, the controller copies its data into separate prediction
`MjData` and integrates the future interval.
Node callbacks are serialized; extracting or rolling out the reference does
not mutate the live estimator state/covariance or controller state.
Measurement age starts at the source's wall-clock publication/acquisition stamp;
it does not measure Vicon camera exposure or SDK buffering latency.
Failed EKF corrections do not publish fresh prediction snapshots or references.

`ekf_prior` reports the existing EKF step count and actual elapsed simulation
duration (which can increase when marker frames are skipped), not an outer
controller interval. It holds the latest nominal QP current reported by hardware
over that elapsed interval; it does not reconstruct the full command history.
`qp_rollout` uses the configured timestep, rounded to the nearest positive
number of steps with a minimum of one. No timestep is changed.
At 200 Hz and 1 ms timestep this is 5 steps/5 ms; at 50 Hz it is 20 steps/20 ms.
Both use the existing `step_current` bus-voltage and optional tendon-friction
mapping. Final `mj_fwdPosition` and `mj_fwdVelocity`
refresh `MjData.ten_velocity` (verified with MuJoCo 3.14.0), avoiding the stale
pre-integration velocity left by `mj_step`.

Over-budget results are logged and **not sent**. A sustained gap then triggers
the hardware command watchdog. Numerical warnings/automatic resets in the
prediction are rejected, not treated as successful zero-velocity predictions.
Missing/stale/invalid encoders, stale estimated state or velocity references,
mode/source/mapping mismatch, drive faults, or feedback communication errors
latch a stop requiring node restart. The stop sends zero current, deliberately
bypassing the nonzero pulling floor, just like shutdown. Existing shutdown still
zeros/disables/closes the motors. `pretension_current` must be zero in this mode.
CAN send failures propagate to the normal shutdown path; a disconnected bus
cannot guarantee delivery of zero/disable. Independent motor firmware watchdogs
and a physical emergency stop remain necessary.

The **total** host current is bounded, not just feedforward; the default
pulling-only interval stays `[-1.9, -0.1]` A. Diagnostics distinguish requested
and wire-quantized current/torque. The QP command is constrained by actuator
and bus limits, without a per-step command-change limit.
Dry-run measured speeds come from final simulated tendon velocities, not
synthetic zero-speed feedback, and repeated commands do not refresh their age.

The default topic recorder includes `/spirob/velocity_feedback`. Per-command
vectors follow its explicit `motor_ids` and `tendon_names`: QP current,
feedforward torque, predicted tendon velocity, raw/limited speed reference,
measured speed and error, host-requested feedback torque, total requested and
sent torque/current, bounds and saturation flags, measured current, encoder
ages, state/command ages, prediction duration and computation time, outer
computation time, and host-feedback computation time. Reference metadata includes:

- `reference_source`, `reference_stamp` (reference time in the measurement clock),
  `reference_wall_time` (origin measurement's wall-clock timestamp), and
  `reference_age_s`. Repeated commands do not refresh the origin timestamp.
- `prediction_input_kind=qp_nominal`: required by both reference consumers;
  references labeled as total-current predictions are rejected.
- `prediction_input_current_a`: the previous nominal QP vector for
  `ekf_prior`, or the new nominal QP vector for `qp_rollout`.
- `prediction_steps` and `prediction_duration_s`: actual integration count/duration.
- `prediction_compute_s`: the already-required EKF prediction/covariance work for
  `ekf_prior`, or the separate rollout cost for `qp_rollout`. It is **not** the
  incremental feedback overhead when reusing the EKF.
- `reference_extract_compute_s`: additional scratch-copy/velocity-refresh cost
  for EKF reuse; zero for `qp_rollout`, where extraction is included in rollout time.

`/spirob/ekf_diagnostics` also records the selected prediction input kind,
current vector and motor IDs on each update, including when `qp_rollout` is selected.

Fault records contain
the stop reason; overrun records retain prediction timings. Simulated current
is labeled via `measurement_source=simulated`. No native motor feedback torque
is claimed: a future native implementation must label host calculations as
**estimates** of the drive's instantaneous feedback.

This assumes taut tendons with negligible stretch/slip. It is an experimental
robustness improvement, **not** a guarantee of matching simulated configuration
or task acceleration. A stationary robot reset from measurement each update
can get a tiny speed reference; even nonzero feedback may remain below
breakaway torque. Inspect reference, error, current, saturation and measured
motion together rather than assuming friction has been overcome.
EKF-prior references still lag the newest QP command and depend on corrected
state estimates. Excluding compensation current removes its direct path back
into the reference predictor, but it does not remove sampling delay, modeling
error, or gain-related instability. This is not a friction observer or a
stability guarantee. Keep gains small and validate separately;
old `qp_rollout` tuning does not automatically transfer.

Offline tests:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q -s \
  tests/test_ekf_velocity_reference.py tests/test_velocity_feedback.py tests/test_hardware_feedback.py
```

The paired timing test measures the same corrected states with both reference
sources at 200 Hz. One development-host run measured controller p95 2.28 ms
with EKF reuse versus 2.95 ms with a separate five-step rollout.
Tests also assert that extracting the EKF reference and consuming it in the
controller call no additional integration steps, preserve estimator state,
and reject stale/mismatched/zero-step references.
An isolated nominal-only, nonzero-gain (`kd=0.1`) 200 Hz dry run checked
2418 commands, 1384 EKF updates and 11646 motor status samples:
no deadline rejections or latched faults, all encoded currents within bounds,
controller p95 1.43 ms / maximum 2.07 ms, and added reference-extraction p95
0.29 ms. Prediction inputs matched the separately reported nominal QP currents,
while motor/plant currents included the velocity correction.
Tests also hold QP current and starting state fixed, vary total/measured current,
and verify identical predictions, covariances and velocity references.
This validates input separation and timing in that offline run, not hardware stability.

The original `qp_rollout` timing stress test explicitly uses 50 Hz and measures the real QP plus a
full 20-step prediction; it checks the 95th percentile against the 20 ms budget
and checks that no late result is sent. Initial tests exceeded 5 ms at 200 Hz
and occasionally 10 ms at 100 Hz, even after removing redundant dynamics
solves. Those rates are **not certified** for this workload. Run timing checks
and the complete dry-run graph on the intended machine; OS scheduling and
more difficult contact states can still cause deadline misses at any rate.
One earlier isolated 50 Hz `qp_rollout` dry run with `kd=0.1` for all motors checked 593 commands:
zero faults, all current limits respected, outer computation p95 7.59 ms and
maximum 12.51 ms against 20 ms. This is offline evidence, not a real-time or
hardware safety guarantee.

### Drive model

The robot XML (`external/spirob_mujoco/models/spirob.xml`) models the AK drives as on the hardware
(report: `docs/drive_model.md`): each drive is a slide DOF with the rotor inertia, driven by a MuJoCo
`dcmotor` in current mode (ctrl in amps; the 24 V limit is inside the actuator) with LuGre stick-slip
friction; the motors sit on a spring-loaded carriage that stands for the robot's axial give; the tendons
are pull-only (positive current pays out a slack tendon); the hinges have friction that holds a pose.

`drive_model` (in `robots.py`) selects what the simulated plants (`virtual_measurement_node`,
`get_state_node`) and `replay_hw` use:

- `current` (default): the previous model, derived from the XML by `spirob_zmq.drive.current_source_model`:
  ideal current sources on the tendons (`<motor gear="31.75">`, bus limit in code), Coulomb tendon
  friction, the CAD hinge stiffness. The controller, the EKF, `hardware_node`, the pose fit and the viewer
  always use it.
- `motor`: the XML as it is. Replayed open loop on the 20261103 runs it is 28 mm from the markers on the
  fit runs and 53 mm on the closed-loop runs, against 158 and 131 mm for `current`.

```bash
python -m spirob_zmq.launch -p drive_model=motor                         # simulated plant with the motor drives
python -m spirob_zmq.lockstep --mode ekf -p drive_model=motor            # controller + EKF against that plant
python -m spirob_zmq.replay_hw <run>.jsonl -p drive_model='"motor"' --plot replay.png
```

The motor model has the carriage and three motors after the robot's 48 coordinates (nq = 52) and three
activations (LuGre bristles). `ROBOT_STATE` and `TRUE_STATE` keep the robot's 48 coordinates; a start pose
from the markers gets its motors placed for the rest tensions (`drive.full_qpos`). The estimator and the
controller share the current-source model: the EKF predicts only 10-20 ms between marker updates, where
the drive model buys little, while it costs a larger, non-smooth state (docs/drive_model.md). The drive
friction can be overridden as profile parameters, in tendon units:
`drive_static_friction` (per motor, N), `drive_coulomb_friction` (N), `drive_stribeck_velocity` (m/s),
`drive_bristle_stiffness` (N/m), `drive_damping` (N s/m). Anything else is in the XML.

### Distributed tendon sliding friction (opt-in)

`tendon_friction_mu=0.0` (default) preserves the existing dynamics. A positive,
dimensionless coefficient enables the capstan approximation in `tendon_friction.py`.
Use a scalar for all motors or a list in actuator order, e.g. `[0.1,0.12,0.1]`.
These are illustrative values, not calibrated coefficients:

```bash
python -m spirob_zmq.launch --mode no_ekf --headless --duration 5 -p tendon_friction_mu=0.1
python -m spirob_zmq.replay_hw path/to/run.jsonl --sweep tendon_friction_mu=0,0.05,0.1
```

The shared parameter enables the same force mapping in the simulated plants,
controller, EKF prediction/linearization, rest settling, and hardware-log replay.
Node-specific overrides can intentionally model plant/estimator mismatch. The
legacy root-level `robot.py` runner and bare MuJoCo XML loading do not apply it.
No XML coefficients or hardware current limits are changed.

Paths must consist only of sites ordered **motor to tip**, with a distal tendon
attachment. Each free span has a length Jacobian `J_j`; the angle between adjacent
span tangents estimates each interior guide's wrap angle `phi_j`. For a taut,
inextensible tendon, the time derivative of the total downstream span length
estimates local material sliding speed `v_j`, positive toward the tip:

```text
T_first = T_motor
T_after_guide_j / T_before_guide_j
    = exp(mu * phi_j * tanh(v_j / tendon_friction_velocity_eps))
tau = -sum(J_j.T * T_j)
```

Wind-in sliding attenuates tension toward the tip; taut pay-out reverses the
ratio. Different guides may slide in different directions. Angles are in radians
and `tendon_friction_velocity_eps` is a positive smoothing speed (default
`1e-4` m/s). At zero sliding speed this regularization gives equal neighboring
tensions: **it is not static friction, hysteresis, or slack modeling**. Routing
site corners approximate real guide contact; actual hole-edge geometry may differ.

The model supports positive-gear stateless tendon motors, negative pulling
effort, and Euler/implicit integration (not RK4). Geometry-dependent corrections
are evaluated explicitly once per physics substep, before solving constraints.
Near reversals, check timestep sensitivity. Positive actuator force raises an
error rather than treating a tendon as a compression member. Thus positive-current
slack pay-out phases in `sysid`/`real_sysid` are outside this model; leave the
coefficient zero for those experiments and keep `current_profile_node` uncompensated.

Existing tendon `frictionloss`, damping, armature, and joint/contact constraints
are retained. The capstan map redistributes the **actuator-induced** tension; it
does not redistribute these existing passive/constraint forces. Interpreting the
lumped tendon terms as reflected drive properties remains an approximation, not
a separate motor/spool/slack state model. Do not fit guide friction twice through
both `tendon_friction_mu` and a lumped term calibrated to whole-robot friction.

The controller uses the distributed input map while preserving the original
kinematic actuator velocity for bus-voltage limits. With friction enabled, EKF
Jacobians finite-difference the complete limited-current step, including tension
redistribution. This is more expensive than MuJoCo's native finite differences;
real-time throughput must be checked before hardware use. First validate in
simulation/replay and identify coefficients from experiments.

The estimator starts from the pose fitted to the markers (`INITIAL_STATE`), not from the keyframe,
so runs can start from any pose. In simulation, `-p virtual_measurement_node.init_pose=random`
starts the plant curled.

### EKF covariance

For the current model, `x = [q, dq]`. Startup (including `init_from=keyframe`),
measured-pose initialization, and divergence resets all use
`P = diag([init_q_std**2] * nq + [init_dq_std**2] * nv)`.
The defaults are `init_q_std=0.1` rad and `init_dq_std=0.001` rad/s.

Process noise comes from independent motor-current errors with
`process_current_std=0.05` A (one standard deviation, not a hard bound).
`discrete_jacobian` returns both discrete state and input Jacobians `(A, B)`
from MuJoCo's `mjd_transitionFD` when distributed sliding friction is disabled.
With it enabled, they differentiate the shared capstan/current-limited step.
No additional timestep factor is needed.
The same input error is held throughout each prediction interval between
measurements, and errors are independent between intervals:

```text
Sigma_u = process_current_std**2 * I
G_0 = 0
G_(j+1) = A @ G_j + B
Q_interval = G_n @ Sigma_u @ G_n.T
P_pred = A**n @ P @ (A**n).T + Q_interval
```

On top of that, `process_q_std` (rad/sqrt(s), default 0) and `process_dq_std` (rad/s/sqrt(s);
1.0 in `robots.py`) add independent noise on every joint angle and velocity,
`Q_interval += diag(process_q_std**2 * dt, process_dq_std**2 * dt)` with `dt = n * timestep`.
The motor currents alone give a rank-3 `Q`: the covariance then collapses and the filter follows the
model instead of the markers. On hardware the model drifts away from a robot that friction holds
still; the velocity noise lets the updates stop that drift. `measurement_noise` (6 mm in `robots.py`)
has to cover the marker error that no pose of the model removes (about 5 mm on the 20261103 runs),
not just the Vicon noise; below that the filter chases it and the estimate jitters.
All markers use this same standard deviation on X, Y, and Z, with independent errors:
`R = measurement_noise**2 * I`. There are no per-segment overrides.

`joint_frictionloss` (N m, not set by default) overrides the model's joint friction, for example
`-p state_estimation_node.joint_frictionloss=0.02` for the estimator only. Replays of the 20261103
runs with 0.02 cut the estimate's marker error at startup and its velocity while the robot is still by more than half.

The estimator subscribes to `SITE_MEASUREMENT` latest-only: if an update takes longer than the
measurement interval, stale measurements are skipped (the prediction spans the gap) rather than
queued. Queued, the estimate fell further behind every update; that was why `jacobian_every=1`
(about 20 ms per update on the lab PC, Vicon frames every 21 ms) ran badly. `jacobian_every`
now only trades CPU for linearization freshness; the estimate barely depends on it.

Here `A**n` denotes a matrix power. The latest matched `(A, B)` pair is held
fixed over the interval, retaining the existing Jacobian refresh cadence.
The nominal state still uses MuJoCo and the existing voltage-limited current
stepping. With distributed sliding friction disabled, the Jacobians describe MuJoCo's
transition at nominal `u`, not the derivative of the external voltage limiter.
With it enabled, the limiter is included in the finite-differenced transition.

The acceleration-relative model and its floor are removed; `process_accel_relative_std`,
`process_accel_std_min`, `process_act_noise`, `process_pos_noise`, `process_vel_noise`,
and `initial_covariance` are no longer used (`process_q_std` and `process_dq_std` replace the joint terms). Models with activation states
(`x = [q, dq, act]`) use `init_act_std=0.0` for their initial activation uncertainty;
their process uncertainty also comes through `B`.

Measurement corrections are capped independently for each joint:
`abs(q_corrected[i] - q_predicted[i]) <= max_joint_q_correction` (default `0.2` rad).
The existing optional `max_q_correction` L2 block limit still applies first.
The affected gain rows are scaled before the Joseph covariance update, and
covariance symmetry is enforced after prediction and correction.
Every update publishes `correction_q_capped_count` and zero-based
`correction_q_capped_indices` on `/spirob/ekf_diagnostics`, together with the other
prediction/update diagnostics. Every correction update logs its update number,
capped-joint count (including zero), total joint count, and cap in the terminal.

## Tools

The controller publishes `/spirob/tracking_state` for its configured `site_name`:
one sample per processed valid state and one per marker measurement. Records
contain the original sample timestamp, source (`estimated`, `vicon`, or
`simulated`), marker name, MuJoCo-frame XYZ position in meters, target position,
and error (`position - target`) with its norm. Missing marker observations are
recorded as invalid with null position/error values, not filled from the estimate.
Estimated samples use forward kinematics of the state received by the controller;
they are available even during its startup delay.

Normal launch recording includes this topic in `ekf_results/{real,sim}/<run>.jsonl.gz`
(gzip-compressed JSON lines, about 6x smaller; `zcat` or `gunzip` reads them, and every tool
here reads both `.jsonl.gz` and plain `.jsonl`). The recorder flushes once a second, so a
recorder that was killed leaves a readable file missing at most its last second.
After shutdown, `ekf_report` also writes `<run>_tracking.csv` next to that recording,
with separate rows per source, sample/recording timestamps, elapsed seconds,
XYZ/target/error columns, and validity. Sources are not interpolated or paired.
The tracking plot uses the recorded target and site metadata for these new runs.
Older runs still use the current profile for plotting and do not produce this CSV.
Recording must be enabled; interrupted postprocessing can be rerun with
`python -m spirob_zmq.ekf_report <run>.jsonl.gz --plot <run>.png`.

```bash
python -m spirob_zmq.topic echo /spirob/robot_state
python -m spirob_zmq.topic hz /spirob/robot_state
python -m spirob_zmq.topic record run.jsonl.gz   # gzip because of the .gz name; run.jsonl records plain text
python -m spirob_zmq.lockstep --duration 5 --out run.jsonl
python -m spirob_zmq.ekf_report run.jsonl --plot ekf.png   # includes estimator errors and, if recorded, motor current feedback vs commanded current
python -m spirob_zmq.replay_hw ekf_results/real/<run>.jsonl --plot replay.png   # model, open loop on the recorded currents, vs recorded motor angles and markers
python tests/test_startup.py && python tests/test_real_measurement_node.py      # startup and marker tracking, offline
python tests/test_drive_model.py                                                  # drive models: robot XML, derived current-source model, stick-slip, ratchet
```

## Hardware

```bash
python -m spirob_zmq.calibrate_frame                     # robot at rest: Vicon -> MuJoCo frame, rerun if the Vicon origin or base moves
python -m spirob_zmq.launch --mode real_ekf -p hardware_node.dry_run=false --duration 20
```

`real_measurement_node` waits until the markers are still, maps them into the MuJoCo frame (from
`base_marker_sites` if static base markers are set up, else `ekf_results/vicon_frame.json`), labels
them by fitting the pose, and then tracks them frame to frame; a segment lost entirely is found again
by its triangle's shape and the chain geometry. Markers on the robot that the estimator does not use
must be listed in `unpublished_sites` (robots.py): they are tracked but not published, and left
untracked a neighbouring triangle is taken for a measured one. `-p hardware_node.pretension_current=-0.1`
holds a small current until the controller starts, to take up tendon slack.

Open-loop keyboard teleop (no estimator or controller): `q/a`, `w/s`, `e/d` pull more/less on
motors 1-3, `+/-` change the step, space releases all, `x` quits (and sends 0 A).

```bash
python -m spirob_zmq.launch --mode teleop                                     # simulated plant + viewer
python -m spirob_zmq.launch --mode real_teleop --no-record                     # drives the motors
python -m spirob_zmq.launch --mode real_teleop -p hardware_node.dry_run=true    # no CAN bus
python -m spirob_zmq.launch --mode real_teleop -p teleop_node.current_limit=1.0
```

`real_teleop` defaults to `hardware_node.dry_run=false`. Currents are clamped to
`[-current_limit, 0]` (default 1.5 A; negative pulls).

Gamepad teleop (`teleop_node` with `input=gamepad`; any game controller, e.g. an Xbox controller over
USB): the left stick bends the robot in the direction it points, as seen from behind the base (up is the side of tendon 1, motor 10), and letting go releases. The stick
direction is split between the two tendons on either side of it, so the pulls add up to that direction.
Full stick is `gain * current_limit` (gain 0.5 at start; LB/RB step it by 0.1), B held releases all,
Menu (or `x` in the terminal) quits. The current changes by at most `slew_rate` (5 A/s) so a flicked
stick cannot jerk the drives. The simulated mode turns the viewer to look down the robot from behind
the base. Standing elsewhere, rotate the stick with `-p teleop_node.stick_rotation_deg=...`;
`tendon_angles_deg` (default `[90,210,330]`) are the bend directions of the three tendons pulled alone.
The controller is read with pygame (SDL) on Linux and Windows, and on macOS through Apple's Game
Controller framework (`pip install pyobjc-framework-GameController`): there SDL only gets input while
its own process is the focused app, so from a terminal the stick reads 0.

```bash
python -m spirob_zmq.launch --mode gamepad                                    # simulated plant + viewer
python -m spirob_zmq.launch --mode real_gamepad                                # drives the motors
python -m spirob_zmq.launch --mode real_gamepad -p teleop_node.gain=0.3        # gentler start
```

### Model identification

#### Mechanics experiments and model parameters

Model parameters can be adjusted while preserving the nominal geometric pattern:

```text
joint stiffness = joint_stiffness_scale * nominal joint stiffness
joint damping   = joint_damping_scale   * nominal joint damping
guide friction  = one shared tendon_friction_mu
```

The scales default to 1 and must be positive. They apply after any explicit
`joint_stiffness`/`joint_damping` overrides, so those can define new nominal values.
These settings leave masses, body inertias, drive gear/current conversion, tendon
armature, tendon damping, and drive/joint dry-friction terms unchanged. In particular,
the damping scale does **not** scale tendon damping.

The `mechanics` current test excites each motor individually at two negative
levels (`mechanics_levels=[-0.25,-0.4]` A) and two ramp durations
(`mechanics_ramp_s=[4,1]` seconds). Each load ramp is followed by `hold_s=2`,
an unload ramp back to `floor_current=-0.1`, and another hold. Other motors stay
at the floor. With three motors the default sequence is about 110 seconds.
It retains the drive profile's current limits and aborts to the floor on
missing/nonfinite/stale motor feedback (`feedback_timeout_s=0.5`).
There are **no motor-angle travel cutoffs**, either within a test or over the
whole sequence. Operator supervision and access to a hardware stop are required;
a manual response may be too slow to prevent damage from abrupt motion.

```bash
# Simulated collection; unlike the old sysid modes, these do not open positive current limits.
python -m spirob_zmq.launch --mode mechanics_sysid --headless --name mechanics_trial1

# Hardware collection: this command drives the motors. Test limits in simulation first.
python -m spirob_zmq.launch --mode real_mechanics_sysid --name mechanics_trial1
```

Set profile-specific parameters with e.g.
`-p 'current_profile_node.mechanics_levels=[-0.25,-0.35]'`.
Both levels must satisfy `in_max <= level < floor_current < 0`. Do not increase
current limits blindly to obtain more excitation. Negative currents
avoid commanded push, but **do not prove the tendons stayed taut**. Check markers,
motor motion, attachment security, and repeatability before treating a run as
identification data. An insufficient preload, no movement, tendon stretch,
or sticking throughout the run can make this model inappropriate.

##### Time-limited pilot after motion onset

The original ramp/hold/unload sequence remains the default. To opt in to a
breakaway-oriented pilot, set `current_profile_node.mechanics_motion_limited=true`
and provide the explicit post-onset duration:

| Parameter (under `current_profile_node`) | Meaning |
|---|---|
| `mechanics_post_onset_s` | Maximum time at the onset current after wind-in onset is detected, in seconds |

The existing `mechanics_motion_limited` option name is retained, but this mode
now limits duration only, not displacement. No duration is assumed or automatically
enabled on hardware. Validation requires a finite positive post-onset duration
and onset threshold. `onset_threshold` defaults to 0.005 rad and detects motion;
it is not a travel cap.
The floor, peak current levels, and ramp durations remain separately configurable.

Each pull ramps toward the configured current ceiling. When active-motor wind-in
exceeds `onset_threshold`, the ramp stops increasing the pull and holds the
current command at detection. It returns **immediately to the floor command**
on the first profile tick that detects the post-onset time limit.
There is no slow unload ramp in this mode. If no
onset occurs, it releases after `ramp_s + hold_s`. It then waits `hold_s` at the
floor before the next pull. Events record onset current and release reason
(`post_onset_time` or `no_motion`) in the normal recording.

The former `max_travel`, `max_total_travel`, and `mechanics_pull_travel` settings
are no longer used and produce a warning if supplied. Large motor travel does
not abort or release a pull, including during recovery. Angle measurements are
still used for motion detection, return-to-start drive tests, and recording.
MuJoCo joint limits are unchanged. Returning to negative preload is **not zero torque
or an emergency stop**. This software does not bound travel or verify that
tendons remain taut. Try offline/simulated checks before supervised hardware
pilots; stick-slip pilot data are not automatically adequate for sliding-only
models.

##### Per-motor feedback freshness

The CAN reader timestamps each decoded status frame using local host receive
time, independent of the adapter's epoch/boot timestamp convention. Hardware
publishing consumes pending feedback independently per motor: an absent motor
is not republished just because another motor sent a frame. Its original receive
timestamp is retained even if publishing is delayed.

The profile uses that timestamp rather than message-delivery time for its
timeout. Repeated/out-of-order stamps do not refresh it; invalid/future stamps
are rejected with a warning. Excitation waits for fresh feedback from every
motor and aborts to the floor when any motor becomes stale after starting.
Legacy messages without `stamp` use local receipt time. This fixes cached
feedback masking a missing motor; it does not detect status frames delayed
inside an adapter/OS receive queue, repair CAN errors, or replace a hardware
watchdog. The configured default adapter is PCAN (`PCAN_USBBUS1`), not necessarily
a SocketCAN `can0` device. Physical communication warnings still require
adapter-appropriate diagnosis.

Collect repeated runs at different levels/speeds and safe starting shapes.
Slow holds primarily constrain stiffness; dynamic responses constrain damping;
sliding at different routing curvatures helps separate mu from stiffness.
Keep at least one independent run for validation. Calibrate drive friction
separately using the old drive tests below.

#### Separate drive-friction tests

`real_sysid` runs low-current drive tests (`current_profile_node`) with the markers recorded. It waits
until the markers are labelled, then for each motor (ids 10, 1, 2):

- `out`: ramps from the -0.1 A floor towards +0.5 A (pays tendon out) at 0.02 A/s until the motor
  turns, drops to 0 A and winds back. The tendon goes slack, so this is the drive's own friction.
- `in`: ramps towards -0.5 A until the motor turns, then drops to the floor at once to limit the slip.
  Drive friction plus what the robot and the other two tendons resist.
- `cycles`: 3 loads to 0.04 A past that breakaway and back: does it ratchet, does anything spring back.
- `reset`: pays the motor out until it is back where it was before `in`.

and finally `together`: all three to -0.45 A, hold, release. Equal pulls barely bend the robot, so
tendon wound in that the markers do not show as bending is tendon stretch or body compression.

"Turns" means 0.03 rad from where the ramp started (a held motor does not move at all).
There is no per-test or total motor-angle travel abort. Peak
currents stay near breakaway (about 0.35-0.4 A on the 20261103 robot); the run takes 3-4 minutes and
exits by itself. Positive current needs the model control range opened: the sysid modes set
`actuator_ctrlrange=[-1.9,0.55]` for hardware_node. `-p current_profile_node.tests='["in 0","reset 0"]'`
runs a subset; `in_max`, `out_max`, `together_max`, and `ramp_rate` set the current levels and rates.

```bash
python -m spirob_zmq.launch --mode real_sysid                                   # drives the motors
python -m spirob_zmq.launch --mode sysid --headless                             # simulated plant, to check the run
```

The breakaway currents, slips and cycle results are logged at the end of the run and recorded with
the commands; `replay_hw` lists them and estimates each drive's friction. It also replays the recorded
currents through the model from the fitted startup pose and reports the model's marker error, overall
and per test. Compare model parameters with `-p` and `--sweep`:

```bash
python -m spirob_zmq.replay_hw ekf_results/real/<run>.jsonl --plot replay.png
python -m spirob_zmq.replay_hw ekf_results/real/<run>.jsonl --sweep tendon_frictionloss=5,8,11 -p 'tendon_friction_solimp=[0.999,0.9999]'
```

Overridable model parameters: `joint_stiffness`, `joint_damping`, `joint_stiffness_scale`,
`joint_damping_scale`, `model_timestep`, `tendon_friction_mu`, `joint_frictionloss`,
`tendon_frictionloss`, `tendon_friction_solimp`, `actuator_ctrlrange`, `base_height`, `drive_model`
and the `drive_*` parameters above.

What the 20261103 runs showed: the drives stick until about 0.35-0.4 A (11-13 N of tendon tension),
then slip in 0.1-0.2 s and stay; unloading to -0.1 A returns nothing. When one tendon winds in, the
other two lengthen through the robot (by the model geometry, from the markers) about 9-10 mm without
their motors turning, and the pulled tendon winds in about twice what its path shortens: tendon
stretch or body compression, which the model (hinge joints, inextensible tendons) does not have.
Limits of the simulated check with `drive_model=current`: MuJoCo tendons can push, so `out` is not
physical in simulation, and MuJoCo's default friction creeps (use `tendon_friction_solimp=[0.999,0.9999]`).
`drive_model=motor` models the stick-slip, the ratchet, the give and slack tendons; see
`docs/drive_model.md` for what it reproduces and what not.
