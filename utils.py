import json
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import os
import pandas as pd

# Import controllers
from controllers import (ControllerResult, IDCLFQPController, ImpedanceController, 
                        ImpedanceQPController, CLFQPController, UOSCController)

# Import Robot class
from robot import Robot, SPIROB_HORZ_BASE_HEIGHT
from sequence_targets import SEQUENCE_HOLD_SECONDS, SEQUENCE_TARGETS

# spirob_horz reaches horizontally into -x from a base raised to
# SPIROB_HORZ_BASE_HEIGHT, so its targets ride a circle in the y-z plane rather
# than the x-z circle the vertical robots use.  Sized from the measured
# static-equilibrium workspace (see SPIROB_HORZ_NOTES.md), which spans
# x in [-0.475, +0.215], y in [-0.196, +0.196], z in [-0.238, +0.223] relative
# to the base.  The radius is set by the tracking experiment rather than the
# set-point one: the arm tracks well up to a tip speed of roughly 0.1 m/s, and
# tip speed is radius * omega, so 0.16 would make everything above omg1
# untrackable.  At 0.08 all five omegas stay usable and the set-point targets
# are still 0.165 m from the rest pose (~35% of the straight-arm reach).
SPIROB_HORZ_TARGET_X = -0.30                    # depth of the target plane
SPIROB_HORZ_TARGET_Z = SPIROB_HORZ_BASE_HEIGHT - 0.03   # centre height
SPIROB_HORZ_TARGET_R = 0.08                     # circle radius


# MyoSuite finger (myofinger): it points along +x from its MCP at (0, 0, 0.3)
# and gravity flexes it toward -z. The targets ride a circle in the y-z plane
# (abduction + flexion) inside MyoSuite's myoFingerReachRandom box. Placed by IK
# so every point on it has a joint solution at least 10 deg inside all joint
# limits; circles around (0.20, *, 0.20) with radius >= 0.04 m run along the
# PIP/MCP limits, and controllers then end up pinned against them.
MYOFINGER_TARGET_X = 0.22
MYOFINGER_CENTER = np.array([0.0, 0.20])        # (y, z) of the circle centre
MYOFINGER_TARGET_R = 0.03


def _myofinger_circle(theta):
    """Target circle for myofinger, and its first two theta-derivatives."""
    c, s = np.cos(theta), np.sin(theta)
    R = MYOFINGER_TARGET_R
    pos = np.array([MYOFINGER_TARGET_X,
                    MYOFINGER_CENTER[0] + R * c,
                    MYOFINGER_CENTER[1] + R * s])
    dpos = np.array([0.0, -R * s, R * c])
    ddpos = np.array([0.0, -R * c, -R * s])
    return pos, dpos, ddpos


def _configure_robot_camera(camera, model, model_name):
    """Apply the saved spirob_clf.py camera pose, or its startup default."""
    view_path = Path("results/camera_views") / f"{model_name}.json"
    if view_path.exists():
        with view_path.open() as source:
            view = json.load(source)
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.azimuth = float(view["azimuth"])
        camera.elevation = float(view["elevation"])
        camera.distance = float(view["distance"])
        camera.lookat[:] = np.asarray(view["lookat"], dtype=float)
        return

    if model_name == "helix":
        camera_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, "ortho_side")
        if camera_id >= 0:
            camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
            camera.fixedcamid = camera_id
            return

    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    if model_name == "spirob_horz":
        camera.azimuth = 0.0
        camera.elevation = -20.0
        azimuth = np.deg2rad(camera.azimuth)
        camera.lookat[:] += 0.08 * np.array(
            [-np.sin(azimuth), np.cos(azimuth), 0.0])
    elif model_name == "myofinger":
        camera.lookat[:] = [0.15, 0.0, 0.22]
        camera.distance = 0.6
        camera.azimuth = -150.0
        camera.elevation = -15.0
    elif model_name == "tendon":
        camera.lookat[:] = [0.10, 0.0, 0.05]
        camera.distance = 0.8
        camera.azimuth = 90.0
        camera.elevation = 0.0
    else:
        camera.lookat[:] = [0.0, 0.0, 0.36]
        camera.distance = 1.2
        camera.azimuth = 90.0
        camera.elevation = -20.0

# --- horizontal sweep demo ('--omega sweep') --------------------------------
# An arc swept about the base's vertical axis, at the radius of the arm's own
# length, in a plane perpendicular to gravity.  Unlike the circle above this is
# deliberately outside the reachable set: the tip only gets 0.443 m from the
# base at rest, so a 0.5 m arc cannot be reached anywhere along it and tracking
# error will be correspondingly large.  That is intended -- the demo is about
# the shape of the motion, not the tracking accuracy.
# Selected with `--experiment tracking --omega sweep`.  The rate is a plain
# parameter: --sweep-omega RAD_PER_S (or --sweep-hz), defaulting to the value
# below.  Peak tip speed is R * half_angle * omega -- 0.055 m/s at the default --
# and the arm tracks to roughly 0.1 m/s, so past ~0.6 rad/s the arc degrades on
# purpose.  Run duration is 4*pi/omega, i.e. two complete sweeps.
SPIROB_HORZ_ARC_KEY = 'sweep'
SPIROB_HORZ_ARC_OMEGA = 0.1 * np.pi             # default sweep rate [rad/s]
SPIROB_HORZ_ARC_R = 0.50                        # arc radius, ~ the arm's length
SPIROB_HORZ_ARC_Z = SPIROB_HORZ_BASE_HEIGHT - 0.04  # the tip's natural rest height
SPIROB_HORZ_ARC_HALF_ANGLE = np.deg2rad(20.0)   # sweep is +/- this about -x


def _spirob_horz_arc(t, omega):
    """Horizontal arc sweep for spirob_horz, in the x-y plane at fixed z.

    The tip angle about the base follows psi(t) = psi_max * sin(omega*t), so the
    arc is swept back and forth smoothly, reversing with zero velocity at each
    end.  The simulation loop runs for 4*pi/omega, i.e. two complete sweeps.
    """
    psi = SPIROB_HORZ_ARC_HALF_ANGLE * np.sin(omega * t)
    dpsi = SPIROB_HORZ_ARC_HALF_ANGLE * omega * np.cos(omega * t)
    ddpsi = -SPIROB_HORZ_ARC_HALF_ANGLE * omega**2 * np.sin(omega * t)

    R = SPIROB_HORZ_ARC_R
    c, s = np.cos(psi), np.sin(psi)
    # psi = 0 points straight out along -x, matching the arm's rest direction.
    pos = np.array([-R * c, R * s, SPIROB_HORZ_ARC_Z])
    # d/dt via the chain rule through psi(t).
    vel = np.array([R * s * dpsi, R * c * dpsi, 0.0])
    acc = np.array([R * (s * ddpsi + c * dpsi**2),
                    R * (c * ddpsi - s * dpsi**2),
                    0.0])
    return {"pos": pos, "vel": vel, "acc": acc}


def _spirob_horz_circle(theta):
    """Target circle for spirob_horz, in the y-z plane at fixed x.

    Returns the position and its first two derivatives with respect to theta,
    so both the set-point and tracking cases can share one definition.
    """
    pos = np.array([SPIROB_HORZ_TARGET_X,
                    SPIROB_HORZ_TARGET_R * np.cos(theta),
                    SPIROB_HORZ_TARGET_Z + SPIROB_HORZ_TARGET_R * np.sin(theta)])
    dpos = np.array([0.0,
                     -SPIROB_HORZ_TARGET_R * np.sin(theta),
                     SPIROB_HORZ_TARGET_R * np.cos(theta)])
    ddpos = np.array([0.0,
                      -SPIROB_HORZ_TARGET_R * np.cos(theta),
                      -SPIROB_HORZ_TARGET_R * np.sin(theta)])
    return pos, dpos, ddpos


# Configure MuJoCo to use the EGL rendering backend (requires GPU)
os.environ["MUJOCO_GL"] = "egl"

def get_omega(omega_str):
    omg = {
        'omg1': 0.1 * np.pi,
        'omg2': 0.2 * np.pi,
        'omg3': 0.3 * np.pi,
        'omg4': 0.4 * np.pi,
        'omg5': 0.5 * np.pi,
        # Horizontal sweep demo; override the rate with --sweep-omega.
        SPIROB_HORZ_ARC_KEY: SPIROB_HORZ_ARC_OMEGA,
    }
    return omg[omega_str]

def resolve_omega(omega_str, sweep_omega=None):
    """Angular rate for a trajectory, in rad/s.

    `sweep_omega` overrides the default rate of the named sweep trajectory and
    is ignored for the numbered omg keys, so the two cannot be confused.
    """
    if sweep_omega is not None and omega_str == SPIROB_HORZ_ARC_KEY:
        if sweep_omega <= 0:
            raise ValueError(f"sweep_omega must be positive, got {sweep_omega}")
        return float(sweep_omega)
    return get_omega(omega_str)

def omega_label(omega_str, sweep_omega=None):
    """Filename tag for a run, so sweeps at different rates do not collide."""
    if sweep_omega is not None and omega_str == SPIROB_HORZ_ARC_KEY:
        return f"{omega_str}_w{float(sweep_omega):g}".replace('.', 'p')
    return omega_str

def circular_trajectory(t, model_name, omega, omega_key=None):
    """
    Circular trajectory through the 4 given points.
    One full revolution in time T.

    `omega_key` selects a named trajectory variant where one exists; currently
    only spirob_horz has one ('sweep', the horizontal arc demo).
    """
    if model_name == 'spirob_horz':
        if omega_key is not None and omega_key.startswith(SPIROB_HORZ_ARC_KEY):
            return _spirob_horz_arc(t, omega)
        theta = omega * t
        pos, dpos, ddpos = _spirob_horz_circle(theta)
        # chain rule: d/dt = omega * d/dtheta
        return {"pos": pos, "vel": omega * dpos, "acc": omega**2 * ddpos}

    if model_name == 'myofinger':
        pos, dpos, ddpos = _myofinger_circle(omega * t)
        return {"pos": pos, "vel": omega * dpos, "acc": omega**2 * ddpos}

    if model_name == 'tendon':
        L = 0.24
        h = L

    elif model_name == 'helix':
        L = 0.45
        h = 0.7


    # Angle
    theta = omega * t

    a = L/3
    b = L/6
    phi = np.pi/4
    x1 = a * np.cos(theta)
    z1 = b * np.sin(theta) - (L-b)

    # Position
    x = x1 * np.cos(phi) - z1 * np.sin(phi)
    y = 0.0
    z = x1 * np.sin(phi) + z1 * np.cos(phi) + h

    # Velocity
    xd = -a * omega * np.sin(theta) * np.cos(phi) - b * omega * np.cos(theta) * np.sin(phi)
    yd = 0.0
    zd =  -a * omega * np.sin(theta) * np.sin(phi)+ b * omega * np.cos(theta) * np.cos(phi) 

    # Acceleration
    xdd = -a * omega**2 * np.cos(theta) * np.cos(phi) + b * omega**2 * np.sin(theta) * np.sin(phi)
    ydd = 0.0
    zdd = -a * omega**2 * np.cos(theta) * np.sin(phi) - b * omega**2 * np.sin(theta) * np.cos(phi)


    pos = np.array([x, y, z])
    vel = np.array([xd, yd, zd])
    acc = np.array([xdd, ydd, zdd])

    return {"pos": pos, "vel": vel, "acc": acc}

def set_target(target_pos, model_name):
    if not isinstance(target_pos, str):   # an explicit position (sampled set points), not a named target
        return np.asarray(target_pos, dtype=float).copy()
    if model_name == 'spirob_horz':
        theta = {'pos1': 0.0, 'pos2': np.pi / 2, 'pos3': np.pi, 'pos4': 3 * np.pi / 2}
        return _spirob_horz_circle(theta[target_pos])[0]
    if model_name == 'myofinger':
        theta = {'pos1': 0.0, 'pos2': np.pi / 2, 'pos3': np.pi, 'pos4': 3 * np.pi / 2}
        return _myofinger_circle(theta[target_pos])[0]

    if model_name == 'tendon':
        L = 0.24
        h = L
    elif model_name == 'helix':
        L = 0.45
        h = 0.7

    # # Position
    theta = np.array([0, np.pi/2, np.pi, 3*np.pi/2])

    a = L/3
    b = L/6
    phi = np.pi/4
    x1 = a * np.cos(theta)
    z1 = b * np.sin(theta) - (L-b)

    # Position
    x = x1 * np.cos(phi) - z1 * np.sin(phi) 
    y = 0.0
    z = x1 * np.sin(phi) + z1 * np.cos(phi) + h

    pos1 = np.array([x[0], y, z[0]])
    pos2 = np.array([x[1], y, z[1]])
    pos3 = np.array([x[2], y, z[2]])
    pos4 = np.array([x[3], y, z[3]])

    targets = {
        'pos1': pos1,
        'pos2': pos2,
        'pos3': pos3,
        'pos4': pos4
    }

    return targets[target_pos]

class SimulationDiverged(RuntimeError):
    """A run that stopped early (bad qacc or a controller error).

    `logs` holds the trimmed logs up to that point, as simulate_model returns them, and `time` the
    simulated time at which it stopped.
    """

    def __init__(self, message, logs, sim_time):
        super().__init__(message)
        self.logs = logs
        self.time = sim_time


def _trim_logs(logs, log_idx, qpos_rows):
    trimmed = {key: arr[:qpos_rows] if key in ('qpos', 'qpos_time') else arr[:log_idx]
               for key, arr in logs.items()}
    return trimmed


def _create_log_arrays(num_steps, control_scheme, experiment, nu, nv):
    """Pre-allocate logging arrays based on what we actually need"""
    logs = {
        'time': np.zeros(num_steps),
        'sim_time': np.zeros(num_steps), 
        'task_error': np.zeros(num_steps),
        'ctrl_time': np.zeros(num_steps),
        'u': np.zeros((num_steps, nu)),
        'qvel': np.zeros((num_steps, nv)),   # generalized (joint) velocities, data.qvel
    }
    
    if control_scheme == 'id_clf_qp':
        logs['V'] = np.zeros(num_steps)

    if experiment == 'sequence':
        logs['setpoint_index'] = np.zeros(num_steps, dtype=int)
    
    # if experiment == 'tracking':
    logs['x'] = np.zeros((num_steps, 3))
    logs['xd'] = np.zeros((num_steps, 3))
    
    return logs

def _log_simulation_data(logs, log_idx, data, control_scheme, experiment, result,
                         t, ctrl_t, target, task_site_name):
    """Log simulation data into pre-allocated arrays."""
    logs['time'][log_idx] = t
    logs['ctrl_time'][log_idx] = ctrl_t
    logs['sim_time'][log_idx] = data.time
    logs['task_error'][log_idx] = result.task_error
    logs['u'][log_idx] = result.control_input.squeeze()
    logs['qvel'][log_idx] = data.qvel

    if control_scheme == 'id_clf_qp' and result.lyapunov_value is not None:
        logs['V'][log_idx] = result.lyapunov_value
        
    if experiment == 'tracking':
        logs['x'][log_idx] = data.site(task_site_name).xpos
        logs['xd'][log_idx] = target["pos"]

    if experiment in ('set', 'sequence'):
        logs['x'][log_idx] = data.site(task_site_name).xpos
        logs['xd'][log_idx] = target
        if experiment == 'sequence':
            logs['setpoint_index'][log_idx] = min(
                int(max(t, 0.0) / SEQUENCE_HOLD_SECONDS),
                3) + 1

def simulate_model(headless=False, control_scheme=None, target_pos=None, controller=None,
                   experiment=None, model_name=None, sim_duration=10.0,
                   omega='omg1', record_video=False, video_fps=30,
                   sweep_omega=None, timestep=None, beta=None, full_id=None, log_qpos=False):
    """Run physics simulation with specified controller and robot.

    `sweep_omega` overrides the rate of the named sweep trajectory, in rad/s.
    It is ignored for every other value of `omega`.

    `timestep` overrides the model's integration timestep, which is also the
    control rate since the controller runs once per step.

    `beta` optionally overrides the robot-specific weight on joint kinetic
    energy in the ID-CLF-QP Lyapunov function. It is ignored by other
    controller types.

    `full_id` (ID-CLF-QP only) enforces all rows of the transformed inverse
    dynamics as hard constraints instead of only the actuated rows. None keeps
    the robot default (robot.full_id).

    `log_qpos` also records data.qpos (and its time) after every physics step, as logs['qpos'] and
    logs['qpos_time'], for rendering a run afterwards (the other logs are every 5 steps).

    A run that diverges or whose controller fails raises SimulationDiverged (a RuntimeError) that
    carries the logs up to that point.
    """
    
    # print(f"Simulating {model_name} with {control_scheme}")
    robot = Robot(model_name, control_scheme, timestep=timestep)
    
    
    # Create controller instance based on control_scheme
    controller_map = {
        'id_clf_qp': IDCLFQPController(beta=beta, full_id=full_id),
        'impedance': ImpedanceController(),
        'impedance_QP': ImpedanceQPController(), 
        'clf_qp': CLFQPController(),
        'uosc': UOSCController()
    }
    controller = controller_map[control_scheme]
    
    # Initialize robot-specific simulation state
    robot.initialize_simulation_state()
        
    # Initialize solution cache
    previous_solution = None

    # Pre-allocate logging arrays for better performance
    dt = robot.model.opt.timestep
    if experiment == 'tracking':
        sim_duration = 4 * np.pi / resolve_omega(omega, sweep_omega)
    elif experiment == 'sequence':
        sim_duration = len(SEQUENCE_TARGETS[model_name]) * SEQUENCE_HOLD_SECONDS
    max_steps = int(sim_duration / dt) + 100  # Add buffer
    log_frequency = 5  # Log every 5 steps
    max_log_steps = max_steps // log_frequency + 1
    
    logs = _create_log_arrays(max_log_steps, control_scheme, experiment, robot.nu, robot.model.nv)
    if log_qpos:
        logs['qpos'] = np.zeros((max_steps, robot.model.nq))
        logs['qpos_time'] = np.zeros(max_steps)
    qpos_rows = 0
    
    t = 0.0
    step_count = 0
    log_idx = 0
    last_sequence_idx = 0

    # Video recording setup
    frames = []
    renderer = None
    video_camera = None
    video_frame_interval = max(1, int(1.0 / (video_fps * dt)))
    if record_video:
        video_camera = mujoco.MjvCamera()
        _configure_robot_camera(video_camera, robot.model, model_name)
        renderer = mujoco.Renderer(robot.model, height=1080, width=800)

    # Main simulation loop
    viewer = None
    if not headless:
        viewer = mujoco.viewer.launch_passive(robot.model, robot.data)
        view_path = Path("results/camera_views") / f"{model_name}.json"
        with viewer.lock():
            _configure_robot_camera(viewer.cam, robot.model, model_name)
            tracked_id = robot.model.site(robot.task_site_name).id
            viewer.opt.sitegroup[0] = 1
            robot.model.site(tracked_id).group = 0
            robot.model.site(tracked_id).rgba[:] = [0.0, 1.0, 0.0, 1.0]
            robot.model.site_size[tracked_id, 0] = 0.008
        if view_path.exists():
            print(f"Loaded saved camera view from {view_path}")

    try:
        while True:
            # Check if viewer mode and viewer is closed
            if not headless and not viewer.is_running():
                break
            t = robot.data.time
            if experiment == 'sequence' and t >= sim_duration:
                break
                
            # Get target based on experiment type
            if experiment == 'tracking':
                w = resolve_omega(omega, sweep_omega)
                target = circular_trajectory(t, model_name, w, omega_key=omega)
            elif experiment == 'sequence':
                sequence_idx = min(int(max(t, 0.0) / SEQUENCE_HOLD_SECONDS),
                                   len(SEQUENCE_TARGETS[model_name]) - 1)
                target = SEQUENCE_TARGETS[model_name][sequence_idx].copy()
                if sequence_idx + 1 != last_sequence_idx:
                    print(f"Set point {sequence_idx + 1}/4 at t={t:.2f}s: "
                          f"{np.array2string(target, precision=3)} "
                          f"(hold {SEQUENCE_HOLD_SECONDS:g}s)")
                    last_sequence_idx = sequence_idx + 1
            else:  # experiment == 'set'
                target = set_target(target_pos, model_name)
            
            # Update robot kinematics
            robot.update_kinematics()
            
            # Compute target data (position, velocities, errors)
            target_vel, target_acc, twist = robot.compute_target_data(experiment, target)
            
            # Call controller directly 
            # Control time is the whole controller call (model queries, QP setup, solve, input),
            # timed here so every controller is measured the same way.
            t_ctrl_start = time.perf_counter()
            result = controller(robot, target_vel, target_acc, twist, previous_solution)
            t_ctrl = time.perf_counter() - t_ctrl_start
            # Update previous_solution from result
            previous_solution = result.previous_solution
            
            # Step physics
            robot.step_simulation()
            # MuJoCo resets the state after a bad acceleration and carries on; stop instead, so a
            # diverged run is reported rather than logged as data
            if robot.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
                raise SimulationDiverged(f"simulation unstable (bad qacc) at t = {robot.data.time:.3f} s",
                                         _trim_logs(logs, log_idx, qpos_rows), robot.data.time)
            if log_qpos and qpos_rows < max_steps:
                logs['qpos'][qpos_rows] = robot.data.qpos
                logs['qpos_time'][qpos_rows] = robot.data.time
                qpos_rows += 1
            
            # Log data periodically
            if step_count % log_frequency == 0 and log_idx < max_log_steps:
                _log_simulation_data(
                    logs, log_idx, robot.data, control_scheme, experiment,
                    result, t, t_ctrl, target, robot.task_site_name)
                log_idx += 1

            # Capture video frame
            if record_video and renderer is not None and step_count % video_frame_interval == 0:
                renderer.update_scene(robot.data, camera=video_camera)
                frames.append(renderer.render().copy())

            # Terminate after fixed duration (10 seconds)
            if experiment == 'tracking' and t >= 4*np.pi/w:
                break
            elif experiment == 'set' and t >= sim_duration:
                break
            
            step_count += 1
            t = robot.data.time
            
            # Update viewer if in viewer mode
            if not headless:
                viewer.sync()
            
            
                
    except SimulationDiverged:
        raise
    except Exception as error:
        raise SimulationDiverged(f"{type(error).__name__} at t = {robot.data.time:.3f} s: {error}",
                                 _trim_logs(logs, log_idx, qpos_rows), robot.data.time) from error
    finally:
        if viewer is not None:
            viewer.close()
        if renderer is not None:
            renderer.close()

    
    # Trim arrays to actual logged data
    actual_logs = _trim_logs(logs, log_idx, qpos_rows)
    print(f"Average Control Time {np.mean(actual_logs['ctrl_time']):.6f} seconds")
    print(f"Simulation finished after {actual_logs['sim_time'][-1]} seconds")

    if record_video and frames:
        import imageio
        video_dir = f"results/{model_name}/{control_scheme}/videos"
        os.makedirs(video_dir, exist_ok=True)
        if experiment == 'set':
            video_path = f"{video_dir}/{experiment}_{control_scheme}_{target_pos}.mp4"
        elif experiment == 'sequence':
            video_path = f"{video_dir}/{experiment}_{control_scheme}.mp4"
        else:
            video_path = f"{video_dir}/{experiment}_{control_scheme}_{omega}.mp4"
        imageio.mimwrite(video_path, frames, fps=video_fps)
        print(f"Video saved to {video_path}")

    return actual_logs

def save_results(results, experiment, control_scheme, model_name, target_pos=None, omega=None):
    """Save simulation results to CSV file."""
    
    # Extract data from results dictionary
    task_error_log = results['task_error']
    time_log = results['time']
    sim_time = results['sim_time']
    u_log = results['u']
    qvel_log = results.get('qvel')
    V_log = results.get('V')
    x_log = results.get('x')
    xd_log = results.get('xd')
    wall_time = results.get('wall_time')
    sim_time_total = results.get('sim_time_total')
    ctrl_time = results.get('ctrl_time')

    # ================================
    # Convert to numpy safely
    # ================================
    u_log = np.asarray(u_log)
    time_log = np.asarray(time_log)
    sim_time_csv = np.asarray(sim_time)
    error_log = np.asarray(task_error_log)

    if V_log is not None:
        V_log = np.asarray(V_log)

    if experiment == "tracking":
        x_log = np.asarray(x_log).squeeze().tolist()
        xd_log = np.asarray(xd_log).squeeze().tolist()
    if experiment in ("set", "sequence"):
        x_log = np.asarray(x_log).squeeze().tolist()
        xd_log = np.asarray(xd_log).squeeze().tolist()

    # ================================
    # Build dataframe
    # ================================
    df = pd.DataFrame()

    df["time"] = time_log
    df["sim_time"] = sim_time_csv

    if V_log is not None:
        df["lyapunov_V"] = V_log

    if experiment == "tracking":
        df["x_log"] = [list(v) for v in x_log]
        df["xd_log"] = [list(v) for v in xd_log]
    if experiment in ("set", "sequence"):
        df["x_log"] = [list(v) for v in x_log]
        df["xd_log"] = [list(v) for v in xd_log]
    if experiment == "sequence":
        df["setpoint_index"] = np.asarray(results["setpoint_index"], dtype=int)

    df["task_error"] = error_log

    # control inputs
    for i in range(u_log.shape[1]):
        df[f"u{i}"] = u_log[:, i]

    # joint velocities (one column per DoF of data.qvel)
    if qvel_log is not None:
        qvel_log = np.asarray(qvel_log)
        df = pd.concat([df, pd.DataFrame(qvel_log, columns=[f"qvel{i}" for i in range(qvel_log.shape[1])])],
                       axis=1)

    # ================================
    # Create folder
    # ================================
    out_dir = f"results/{model_name}/{control_scheme}"
    os.makedirs(out_dir, exist_ok=True)

    if experiment == "set":
        csv_path = f"{out_dir}/{experiment}_{control_scheme}_{target_pos}.csv"
    elif experiment == "sequence":
        csv_path = f"{out_dir}/{experiment}_{control_scheme}.csv"
    else:
        csv_path = f"{out_dir}/{experiment}_{control_scheme}_{omega}.csv"

    # ================================
    # Compute performance metrics
    # ================================
    if wall_time is not None and sim_time_total is not None:
        rtf = sim_time_total / wall_time
    else:
        rtf = None

    # ================================
    # Write CSV with metadata header
    # ================================
    with open(csv_path, "w") as f:

        f.write("# ===== Simulation Performance =====\n")

        if wall_time is not None:
            f.write(f"# wall_clock_time,{wall_time:.6f}\n")

        if sim_time_total is not None:
            f.write(f"# physics_time,{sim_time_total:.6f}\n")

        if rtf is not None:
            f.write(f"# real_time_factor,{rtf:.6f}\n")

        if ctrl_time is not None:
            f.write(f"# control_time,{np.mean(ctrl_time):.6f}\n")

        f.write("# ==================================\n\n")

        df.to_csv(f, index=False)

    print(f"Saved CSV to {csv_path}")
    return csv_path

def auto_frame_camera(model, data, cam_name="side_perp", scale=2.2):
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cam_id == -1:
        return

    extent = model.stat.extent
    center = model.stat.center

    distance = scale * extent

    # Position: straight along -Y
    model.cam_pos[cam_id] = np.array([
        center[0],
        center[1] - distance,
        center[2]
    ])

    # Look at robot center
    model.cam_target[cam_id] = center

    # FORCE ORTHOGRAPHIC
    model.cam_orthographic[cam_id] = 1

