from xml.parsers.expat import model
from scipy.sparse import csr_matrix
import numpy as np
import mujoco
from pathlib import Path
from scipy import linalg


# SpiRob horizontal base height used by spirob_clf.py and the shared runner.
# utils.set_target/circular_trajectory also place targets relative to it.
SPIROB_HORZ_BASE_HEIGHT = 0.125
SPIROB_TRACKED_SITE = "marker_seg_14_2"


class Robot:
    """Unified robot class that encapsulates robot-specific configurations and MuJoCo model"""
    
    # Simulation scenes shared by the normal runner and spirob_clf.py.  The
    # horizontal helix/tendon scenes have distinct filenames, while
    # spirob_horz shares the spirob/ directory because meshdir="assets"
    # resolves relative to it.
    MODEL_PATH_OVERRIDES = {
        'helix': Path("mujoco_models") / "helix" / "helix_horz_control.xml",
        'helix9': Path("mujoco_models") / "helix" / "helix_tendon_control.xml",
        'tendon': Path("mujoco_models") / "tendon" / "tendon_horz_control.xml",
        'spirob_horz': Path("mujoco_models") / "spirob" / "spirob_horz_control.xml",
        'myohand5': Path("mujoco_models") / "myohand" / "myohand5_control.xml",
    }

    # Robots driven through tendons, where B must be rebuilt from
    # data.actuator_moment every step rather than held static.
    TENDON_ROBOTS = ('spirob_horz', 'helix9')
    # Robots driven by MuJoCo muscle actuators. B is rebuilt every step from
    # the moment arms and the force-length-velocity gain, the input u is the
    # muscle activation, and the passive muscle force goes into h.
    MUSCLE_ROBOTS = ('myofinger', 'myohand', 'myohand5')

    def __init__(self, model_name: str, control_scheme: str, timestep: float = None,
                 model_path: Path = None):
        self.model_name = model_name
        self.model = self._load_model(model_path)
        self.data = mujoco.MjData(self.model)
        self.model.opt.gravity = (0, 0, -9.81)
        self.control_scheme = control_scheme
        # Defaults that individual robot configs may override.
        self.pinv_rcond = None       # None -> numpy's default pinv cutoff
        self.override_passives = True  # blanket-assign stiffness/damping at init
        self.base_height = None      # None -> leave the base where the XML puts it
        self.timestep = None         # None -> keep the model's own timestep
        self.beta = 0.0  # default kinetic-energy weight; robot configs may override
        self.include_constraint_forces = False  # carry qfrc_constraint in h
        self.act_slack = 0.0        # ID-CLF-QP: weight of the slack on the actuated rows, 0 = off
        self.use_clf = True         # ID-CLF-QP: False drops the CLF row (ablation only)
        # Generalized force from actuator terms that do not scale with u (the
        # passive muscle force); kept in h. Zero for the non-muscle robots.
        self.actuator_bias_torque = np.zeros(self.model.nv)
        self.invert_activation = False  # muscle robots: see apply_control_input
        self.task_site_names = None     # several task sites: the task is their stacked positions (myohand5)
        self._setup_robot_config()
        # An explicit timestep from the caller beats the robot config, which in
        # turn beats whatever the model file declares.  The controller runs once
        # per step, so this sets the control rate too.
        if timestep is not None:
            self.timestep = timestep
        if self.timestep is not None:
            self.model.opt.timestep = self.timestep
        self.site_id = self.model.site(self.task_site_name).id


    def _load_model(self, model_path: Path = None):
        """Load MuJoCo model from standard path convention"""
        if model_path is None:
            model_path = self.MODEL_PATH_OVERRIDES.get(
                self.model_name,
                Path("mujoco_models") / self.model_name / f"{self.model_name}_control.xml")
        else:
            model_path = Path(model_path)
        return mujoco.MjModel.from_xml_path(str(model_path.absolute()))

    def _setup_robot_config(self):
        """Configure robot-specific parameters"""
        if self.model_name == 'tendon':
            self.task_site_name = 'ee'
            self.beta = 10.0
            self.reg_task_acc = 0.5
            self.task_dim = 3
            self.control_limits = (-1.0, 1.0)
            self.nu = 2
            # Static input matrices
            self.B = np.array([[0.1, 0.0], [0.1, 0.0], [0.0, 0.1], [0.0, 0.1]])
            self.B_applied = np.array([[1, 0.0], [-1, 0.0], [0.0, 1], [0.0, -1]])
            self.pinv_B = np.linalg.pinv(self.B)
            self._update_basis()
            # Control gains and passive properties
            self.damping, self.stiffness = 0.05, 0.01
            self.Kp = 1500
            self.Kd = 2 * np.sqrt(self.Kp)
            self.e = 0.01
            self.reg_u = 0.2
            self.reg_qdd = 0.02
            # Passive force sign (tendon uses -data.qfrc_passive)
            self.passive_sign = -1
            # Regularization coefficients for optimization
            if self.control_scheme == 'impedance_QP':
                self.Kp = 5000
                self.Kd = 2 * np.sqrt(self.Kp)

            self.reg_dl = 1000
            # Control constraint bounds
            self.lower_bounds = np.full((self.nu, ), self.control_limits[0])
            self.upper_bounds = np.full((self.nu, ), self.control_limits[1])
            
        elif self.model_name == 'helix':
            self.task_site_name = 'ee'
            self.beta = 100
            self.reg_task_acc = 5.5
            self.task_dim = 6
            self.control_limits = (-25.0, 25.0)
            self.nu = 9
            # Static input matrix
            self.B = np.zeros((36, 9))
            for i in range(3):
                for j in range(4):
                    row_start = i * 12 + j * 3
                    col_start = i * 3
                    self.B[row_start:row_start+3, col_start:col_start+3] = np.eye(3)
            self.B_applied = self.B  # Use same matrix
            self.pinv_B = np.linalg.pinv(self.B)
            self._update_basis()

            # Selection matrix
            self.sel = np.ones((self.nu,))
            self.sel[[2, 5, 8]] = 0.0
            # Control gains
            self.Kp = 300
            self.Kd = 2 * np.sqrt(self.Kp)
            self.damping, self.stiffness = 0.2, 0.2
            self.e = 0.04
            # Keep the XML's compression springs (comp joints: stiffness 124.44, damping 20); only joints without
            # their own passive properties get stiffness/damping 0.2. Before 2026-12-13 every joint was set to 0.2,
            # which removed the compression springs, and the passive sign was +1 (wrong: the controllers' h must be
            # bias - qfrc_passive, as for the other robots); together they made helix's model inconsistent.
            self.passive_override_mode = 'unset'
            self.passive_sign = -1
            # Regularization coefficients for optimization
            self.reg_qdd = 0.2
            self.reg_u = 0.2
            self.reg_dl = 1000    

            # Control constraint bounds (incorporate selection logic)
            self.lower_bounds = self.control_limits[0] * self.sel
            self.upper_bounds = np.full((self.nu, ), self.control_limits[1])
            
        elif self.model_name == 'helix9':
            # Helix driven by its 9 cables (helix_bowden.xml via helix_tendon_control.xml; generated by
            # mujoco_models/helix/make_helix_bowden.py): 3 Bowden-routed cables per module, pull-only motors (ctrl in
            # [-1.9, 0], gear 31.75). B is the cable moment-arm matrix, rebuilt every step (TENDON_ROBOTS).
            self.task_site_name = 'ee'
            self.task_dim = 3
            self.nu = self.model.nu
            self.lower_bounds = self.model.actuator_ctrlrange[:, 0].copy()
            self.upper_bounds = self.model.actuator_ctrlrange[:, 1].copy()
            self.control_limits = (float(self.lower_bounds.min()), float(self.upper_bounds.max()))
            self.override_passives = False
            self.passive_sign = -1
            # The compression joints' lower limit is the helicoid's stiff extension stop; it carries the weight of
            # the arm below it, so its force belongs in h.
            self.include_constraint_forces = True
            self._helix9_passive0 = (self.model.jnt_stiffness.copy(), self.model.dof_damping.copy())
            self.set_helix9_passives()
            self.update_input_matrix()
            self.B_applied = self.B
            self.sel = np.ones((self.nu,))
            self.Kp = 90.0
            self.Kd = 2 * np.sqrt(self.Kp)
            self.e = 0.04
            self.reg_task_acc = 5.5
            self.reg_qdd = 0.2
            self.reg_u = 0.2
            self.reg_dl = 1000
            self.beta = 100     # ID-CLF-QP's settings: see the id_clf_qp block below

        elif self.model_name == 'spirob_horz':
            self.task_site_name = SPIROB_TRACKED_SITE
            self.beta = 50.0   # 200 before 2026-12-08; 50 tracks planned trajectories about 2x better (planning/README.md)
            self.reg_task_acc = 0.5
            self.task_dim = 3
            self.nu = self.model.nu
            # Match spirob_clf.py's current-source actuator interpretation.
            self.lower_bounds = self.model.actuator_ctrlrange[:, 0].copy()
            self.upper_bounds = self.model.actuator_ctrlrange[:, 1].copy()
            self.control_limits = (float(self.lower_bounds[0]),
                                   float(self.upper_bounds[0]))
            self.pinv_rcond = 1e-2
            self.include_constraint_forces = True
            # Keep XML-defined passive stiffness and damping unchanged.
            self.override_passives = False
            # Match spirob_clf.py's base pose and gravity-settle duration.
            self.base_body = 'segment_1__configuration_default'
            self.base_height = SPIROB_HORZ_BASE_HEIGHT
            self.settle_time = 5.0
            # Dynamic B matrix - computed at runtime (via update_input_matrix after mj_fwdPosition)
            self.update_input_matrix()
            self.B_applied = np.eye(self.nu)
            self.sel = np.ones((self.nu, 1))
            # Control gains
            self.Kp, self.Kd = 2000.0, 2 * np.sqrt(2000.0)
            self.e = 0.03
            if self.control_scheme == 'impedance_QP':
                self.Kp, self.Kd = 1000.0, 2 * np.sqrt(1000.0)

            # Passive force sign (spirob uses -data.qfrc_passive)
            self.passive_sign = -1
            # Regularization coefficients for optimization
            self.reg_qdd = 0.2
            self.reg_u = 0.5
            self.reg_dl = 1000
            # Actuator bounds were read from the scene ctrlrange above.

        elif self.model_name == 'myofinger':
            # MyoSuite's muscle finger (myoFingerReach*/myoFingerPose*): 4 hinge
            # DoF, 5 muscles on spatial tendons. Over-actuated (nu > nv, rank
            # B = nv) with unilateral inputs, activation in [0, 1].
            self.task_site_name = 'IFtip'
            self.task_dim = 3
            self.nu = self.model.nu
            self.lower_bounds = self.model.actuator_ctrlrange[:, 0].copy()
            self.upper_bounds = self.model.actuator_ctrlrange[:, 1].copy()
            self.control_limits = (float(self.lower_bounds[0]),
                                   float(self.upper_bounds[0]))
            # Keep the upstream joint damping/armature and muscle passive forces.
            self.override_passives = False
            self.passive_sign = -1
            # Joint and tendon length limits act during the motion.
            self.include_constraint_forces = True
            # Command the activation the controller asks for, not the muscle
            # excitation: invert the activation dynamics in apply_control_input.
            self.invert_activation = True
            # beta > 0 hurts here: joint kinetic energy is tiny, but its rate
            # beta qdot' B u is large (B ~ 1e2 N m per unit activation).
            self.beta = 0.0
            # J ~ 0.2 m, so J^T J ~ 0.04; this puts the task-acceleration term
            # on the scale of the qdd/u regularizers.
            self.reg_task_acc = 500.0
            self.Kp = 400.0
            self.Kd = 2 * np.sqrt(self.Kp)
            self.e = 0.05
            self.reg_qdd = 0.02
            self.reg_u = 0.2
            self.reg_dl = 1000
            self.update_input_matrix()
            self.B_applied = np.eye(self.nu)

        elif self.model_name in ('myohand', 'myohand5'):
            # MyoSuite's MyoHand (myoHandReach*/myoHandPose*): 23 hinge DoF (forearm, wrist, thumb,
            # fingers), 39 muscles on spatial tendons. Over-actuated (nu > nv) with unilateral inputs,
            # activation in [0, 1]. Task: the index fingertip. Settings copied from myofinger (untuned).
            self.task_site_name = 'IFtip'
            self.task_dim = 3
            if self.model_name == 'myohand5':
                # All five fingertips (as in MyoSuite's myoHandReach*): the task is their 15 stacked positions.
                self.task_site_names = ('THtip', 'IFtip', 'MFtip', 'RFtip', 'LFtip')
                self.task_dim = 3 * len(self.task_site_names)
            self.nu = self.model.nu
            self.lower_bounds = self.model.actuator_ctrlrange[:, 0].copy()
            self.upper_bounds = self.model.actuator_ctrlrange[:, 1].copy()
            self.control_limits = (float(self.lower_bounds[0]), float(self.upper_bounds[0]))
            self.override_passives = False
            self.passive_sign = -1
            self.include_constraint_forces = True
            self.invert_activation = True
            self.beta = 0.0
            self.reg_task_acc = 500.0
            self.Kp = 400.0
            self.Kd = 2 * np.sqrt(self.Kp)
            self.e = 0.05
            self.reg_qdd = 0.02
            self.reg_u = 0.2
            self.reg_dl = 1000
            self.update_input_matrix()
            self.B_applied = np.eye(self.nu)

        if self.control_scheme == 'id_clf_qp':
            self.reg_qdd = 2.0
            self.reg_u = 1.5
            self.reg_dl = 1000.0
            self.reg_unact = 0.0
            self.full_id = False
            if self.model_name == 'helix9':
                # Tuned on helix9/suite.py at Kp = 90 (large, fast moves with long holds): the shared weights above
                # plus the slack on the actuated rows, a smaller input penalty and a slower Lyapunov rate (e sets both
                # Pe and the decay rate 1/e).
                self.reg_u = 0.2
                self.e = 0.2
                self.act_slack = 300.0
            elif self.model_name in ('myohand', 'myohand5'):
                # Tuned on the MyoHand (index fingertip) reach cases (~/scratch/tendon_clf/myohand, 2026-12-18): softer gains, a much
                # smaller q-acceleration penalty and a slower Lyapunov rate. No act_slack (it hurt here).
                self.Kp = 100.0
                self.Kd = 2 * np.sqrt(self.Kp)
                self.reg_qdd = 0.05
                self.e = 0.2
            if self.model_name in ('helix9', 'myohand', 'myohand5', 'spirob_horz'):
                # No input penalty (w3 -> 0; 1e-9 keeps the QP strictly convex). On the paper's robots it matched or
                # beat the tuned values (helix9 0.2, MyoHand and SpiRob 1.5): set-point sequence, the helix9 reach
                # suite, SpiRob's 30 plans. The one loss: MyoHand index-tip reaches, median 1.1 -> 4.1 mm (2026-12-19).
                self.reg_u_tuned = self.reg_u
                self.reg_u = 1e-9

        # Compute Control Lyapunov Function matrices
        self._setup_clf_matrices()
        
    def set_helix9_passives(self, bend=10.0, axial=10.0, hinge_damping=0.1, slide_damping=20.0):
        """helix9's joint springs and damping, relative to the model file (helix_bowden.xml).

        bend, axial: multipliers on the file's hinge (0.0642 N m/rad) and compression (248.8 N/m) stiffness, the paper's
        values. hinge_damping (N m s/rad), slide_damping (N s/m): absolute; None keeps the file's (1.0 and 60, far
        overdamped). The defaults are the robot the helix9 controllers were tuned on: plucked, it rings at ~1 Hz with a
        damping ratio of ~0.09. set_helix9_passives(1, 1, None, None) gives the model file unchanged.
        """
        m = self.model
        k0, d0 = self._helix9_passive0
        hinge = m.jnt_type == mujoco.mjtJoint.mjJNT_HINGE
        m.jnt_stiffness[:] = k0
        m.jnt_stiffness[hinge] *= bend
        m.jnt_stiffness[~hinge] *= axial
        m.dof_damping[:] = d0
        hinge_dof = hinge[m.dof_jntid]
        if hinge_damping is not None:
            m.dof_damping[hinge_dof] = hinge_damping
        if slide_damping is not None:
            m.dof_damping[~hinge_dof] = slide_damping

    def _setup_clf_matrices(self):
        """Pre-compute invariant matrices for control"""
        m = self.task_dim
        
        # Control Lyapunov Function matrices
        self.F = np.zeros((2*m, 2*m))
        self.F[:m, m:] = np.eye(m, m)
        self.G = np.zeros((2*m, m))
        self.G[m:, :] = np.eye(m)
        
        self.Pe = linalg.block_diag(np.eye(m) / self.e, np.eye(m)).T @ linalg.solve_continuous_are(self.F, self.G, np.eye(2*m), np.eye(m)) @ linalg.block_diag(np.eye(m) / self.e, np.eye(m))
        # Cache constant matrix products used every control step
        self.PeG = self.Pe @ self.G
        self.FTPe_PeF = self.F.T @ self.Pe + self.Pe @ self.F
        
    def get_passive_forces(self):
        """Get passive forces with correct sign for each robot (plus constraint forces if enabled)."""
        passive = self.passive_sign * self.data.qfrc_passive
        if self.include_constraint_forces:
            passive = passive - self.data.qfrc_constraint
        # Passive muscle force: in qfrc_actuator, not qfrc_passive, but it does
        # not scale with u, so it belongs with h (M qdd + h = B u).
        return passive - self.actuator_bias_torque

    def get_control_constraints(self, u_var):
        """Get control constraints for optimization (robot-agnostic)"""
        lb, ub = self.get_control_bounds()
        constraints = []
        constraints.append(lb <= u_var)
        constraints.append(u_var <= ub)
        return constraints

    def get_control_bounds(self):
        """Control bounds: the static ctrlrange, or for muscle robots with
        activation inversion, the activations reachable in one step."""
        if self.model_name in self.MUSCLE_ROBOTS and self.invert_activation:
            return self.activation_bounds()
        return self.lower_bounds, self.upper_bounds

    def activation_bounds(self):
        """Activation range reachable in one step with excitation in ctrlrange.

        The activation is a first-order filter of the excitation (see
        activation_to_ctrl), so it cannot jump: full excitation raises it by at
        most dt (1 - act) / tau_act(act), zero excitation lowers it by at most
        dt act / tau_deact(act). Deactivation (tau_deact = 40 ms) is the slow
        side. Using these as the QP's input box keeps the planned forces ones
        the muscles can produce.
        """
        m, d = self.model, self.data
        act = d.act[m.actuator_actadr].copy()
        a = np.clip(act, 0.0, 1.0)
        dt = m.opt.timestep
        tau_rise = m.actuator_dynprm[:, 0] * (0.5 + 1.5 * a)
        tau_fall = m.actuator_dynprm[:, 1] / (0.5 + 1.5 * a)
        ub = act + dt * (self.upper_bounds - act) / tau_rise
        lb = act + dt * (self.lower_bounds - act) / tau_fall
        return (np.clip(lb, self.lower_bounds, self.upper_bounds),
                np.clip(ub, self.lower_bounds, self.upper_bounds))

    def get_actuator_moment_matrix(self):
        """Convert MuJoCo's sparse actuator moment matrix to dense."""
        moment = np.zeros((self.model.nu, self.model.nv))

        for i in range(self.model.nu):
            start = int(self.data.moment_rowadr[i])
            count = int(self.data.moment_rownnz[i])

            cols = self.data.moment_colind[start:start + count]
            vals = self.data.actuator_moment[start:start + count]

            moment[i, cols] = vals

        return moment
    
    def _update_basis(self):
        """Coordinates splitting the inverse dynamics into actuated/unactuated rows.

        Underactuated (rank B = nu < nv): T = [B^T; N] with N spanning null(B^T),
        and the first nu rows of T^-T (M qdd + h - B u) are the actuated ones.
        Fully/over-actuated (nu >= nv, e.g. a redundant muscle set): every row
        is actuated, T = I, and self.n_act = nv.
        """
        nv, nu = self.B.shape
        # Decided by the shapes, not the numerical rank: a muscle whose
        # force-length gain drops to zero momentarily removes a column, but the
        # inverse dynamics stay satisfiable (qdd is free), and T = [B^T; N] needs nu < nv.
        if nu >= nv:
            self.T = np.eye(nv)
            self.n_act = nv
        else:
            self.T, _ = self.complete_basis(self.B.T)
            self.n_act = nu
        self.Tinv = np.linalg.inv(self.T)
        self.TinvT = self.Tinv.T

    def update_muscle_terms(self):
        """Per-muscle active gain and passive force at the current state.

        MuJoCo's muscle force is gain(l, v) * act + bias(l), so with the moment
        matrix R the generalized actuator force is R^T diag(gain) act + R^T bias.
        Returns (gain, bias), each of length nu.
        """
        m, d = self.model, self.data
        gain = np.empty(m.nu)
        bias = np.empty(m.nu)
        for i in range(m.nu):
            gain[i] = mujoco.mju_muscleGain(
                d.actuator_length[i], d.actuator_velocity[i],
                m.actuator_lengthrange[i], m.actuator_acc0[i], m.actuator_gainprm[i, :9])
            bias[i] = mujoco.mju_muscleBias(
                d.actuator_length[i], m.actuator_lengthrange[i],
                m.actuator_acc0[i], m.actuator_biasprm[i, :9])
        return gain, bias

    def update_input_matrix(self):
        """Update input matrix - static for tendon/helix, dynamic for spirob and muscles"""
        if self.model_name in self.MUSCLE_ROBOTS:
            # actuator_length/velocity and the moments come from mj_fwdPosition /
            # mj_fwdVelocity; the runner's mj_step leaves them current for the
            # state the controller sees.
            if not np.any(self.data.actuator_moment):
                mujoco.mj_forward(self.model, self.data)
            R = self.get_actuator_moment_matrix()
            gain, bias = self.update_muscle_terms()
            self.B = R.T * gain                       # R^T diag(gain), (nv, nu)
            self.actuator_bias_torque = R.T @ bias
            self.pinv_B = np.linalg.pinv(self.B)
            self._update_basis()
            self.B_applied = np.eye(self.nu)
        elif self.model_name in self.TENDON_ROBOTS:
            if not np.any(self.data.actuator_moment):
                mujoco.mj_forward(self.model, self.data)

            moment = self.get_actuator_moment_matrix()
            self.B = moment.T
            if self.pinv_rcond is None:
                self.pinv_B = np.linalg.pinv(self.B)
            else:
                self.pinv_B = np.linalg.pinv(self.B, rcond=self.pinv_rcond)

            self._update_basis()
            self.B_applied = self.B
        # For tendon/helix, B matrix is static and already computed

    def complete_basis(self, B, tol=1e-10, return_full=True):
        """
        Given B in R^{m x n} with m < n, compute J in R^{(n-r) x n}
        whose rows span the nullspace of B, where r = rank(B).

        If B has full row rank (r = m), then stacking [B; J] gives an n x n
        invertible matrix.
        """
        B = np.asarray(B, dtype=float)
        if B.ndim != 2:
            raise ValueError("B must be 2D")
        m, n = B.shape
        if m >= n:
            raise ValueError("Require m < n for basis completion by stacking rows.")

        U, s, Vt = np.linalg.svd(B, full_matrices=True)
        r = np.sum(s > tol * (s[0] if s.size else 1.0))

        N = Vt[r:, :]   # rows span nullspace(B)

        if return_full:
            T = np.vstack((B, N))
            return T, N
        return N
    
    def initialize_simulation_state(self):
        """Initialize robot-specific simulation state and model parameters."""
        print("Initializing robot configuration...")
        if self.override_passives:
            # 'all' (default): every joint gets self.stiffness / self.damping.
            # 'unset': only joints whose XML sets no stiffness (resp. damping) get them; joints with their own
            # passive properties keep them (e.g. helix's compression springs, stiffness 124.44 / damping 20).
            if getattr(self, 'passive_override_mode', 'all') == 'unset':
                m_ = self.model
                for j in range(m_.njnt):
                    if m_.jnt_stiffness[j] == 0.0:
                        m_.jnt_stiffness[j] = self.stiffness
                    dof = m_.jnt_dofadr[j]
                    if m_.dof_damping[dof] == 0.0:
                        m_.dof_damping[dof] = self.damping
            else:
                self.model.jnt_stiffness[:] = self.stiffness
                self.model.dof_damping[:] = self.damping
        if self.base_height is not None:
            # Done here rather than in the XML: spirob_horz.xml is generated by
            # onshape-to-robot and would lose the edit on regeneration.
            self.model.body_pos[self.model.body(self.base_body).id][2] = self.base_height
        if self.model_name == 'helix':
            self.data.qpos[2] = 0.0
        elif self.model_name == 'myofinger':
            key_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_KEY, 'init')
            mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
            mujoco.mj_forward(self.model, self.data)
        elif self.model_name == 'spirob_horz':
            key_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_KEY, 'init')
            if key_id < 0:
                raise ValueError("The SpiRob model is missing its 'init' keyframe")
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[:] = self.model.key_qpos[key_id]
            self.data.qvel[:] = 0.0
            self.data.ctrl[:] = 0.0
            for _ in range(round(self.settle_time / self.model.opt.timestep)):
                mujoco.mj_step(self.model, self.data)
            self.data.qvel[:] = 0.0
            self.data.time = 0.0
            mujoco.mj_forward(self.model, self.data)

    def compute_jacobian_derivative(self, site_id, h=1e-6, J_precomputed=None):
        """
        Compute the time derivative of the Jacobian for this robot
        
        Parameters:
        - site_id: ID of the site for Jacobian computation
        - h: Small positive step for numerical differentiation
        - J_precomputed: optional (task_dim, nv) Jacobian already computed this step.
          If provided, skips the initial kinematics update and Jacobian evaluation.
        
        Returns:
        - Jdot: The time derivative of the Jacobian
        """
        # Step 1 & 2: Get the Jacobian at the current state.
        # If the caller already computed it this step, reuse it to skip redundant
        # mj_kinematics + mj_comPos + mj_jacSite calls.
        if J_precomputed is not None:
            J = np.zeros((6, self.model.nv))
            J[:self.task_dim] = J_precomputed
        else:
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            J = np.zeros((6, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, J[:3], J[3:], site_id)
        
        # Step 3: Integrate position using velocity
        qpos_backup = np.copy(self.data.qpos)  # Backup original qpos
        mujoco.mj_integratePos(self.model, self.data.qpos, self.data.qvel, h)
        
        # Step 4: Update kinematics again
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        
        # Step 5: Compute the new Jacobian
        Jh = np.zeros((6, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, Jh[:3], Jh[3:], site_id)
        
        # Step 6: Compute Jdot
        Jdot = (Jh - J) / h
        
        # Step 7: Restore qpos
        self.data.qpos[:] = qpos_backup
        
        return Jdot
    
    def discrete_jacobian(self, x, u):
        """
        Use MuJoCo's mjd_transitionFD to compute A, B at (x,u).
        This is 1st derivative wrt x, u of the discrete transition function x_{k+1}=f(x_k,u_k).
        By default it uses the dimension 2*nv (position and velocity).
        Adjust if your system dimension is different.
        """
        nq = self.model.nq
        nv = self.model.nv

        Nx = 2 * nv
        Nu = self.model.nu
        
        # Set the state for this linearization point
        self.data.qpos[:] = x[:nq]
        self.data.qvel[:] = x[nq:nq+nv]
        mujoco.mj_forward(self.model, self.data)
        self.data.ctrl[:] = u
        
        # We now call mjd_transitionFD
        A = np.zeros((Nx, Nx))
        B = np.zeros((Nx, Nu))
        eps = 1e-5
        flg_centered = 1
        mujoco.mjd_transitionFD(self.model, self.data, eps, flg_centered, A, B, None, None)
        return A, B
    
    def get_coriolis_and_gravity(self):
        """Get Coriolis and gravity forces"""
        nv = self.model.nv  # number of degrees of freedom

        # Calculate gravity vector
        g = np.zeros(nv)
        dummy = np.zeros(nv,)
        mujoco.mj_factorM(self.model, self.data)  # Compute sparse M factorization
        mujoco.mj_rne(self.model, self.data, 0, dummy)  # Run RNE with zero acceleration and velocity
        g = self.data.qfrc_bias.copy()

        # Calculate Coriolis matrix
        C = np.zeros((nv, nv))
        q_vel = self.data.qvel.copy()

        # Compute each column of C using finite differences
        eps = 1e-6
        for i in range(nv):
            # Save current state
            vel_orig = q_vel.copy()

            # Perturb velocity
            q_vel[i] += eps
            self.data.qvel = q_vel

            # Calculate forces with perturbed velocity
            mujoco.mj_rne(self.model, self.data, 0, dummy)
            tau_plus = self.data.qfrc_bias.copy()
            # Restore original velocity
            q_vel = vel_orig
            self.data.qvel = q_vel

            # Compute column of C using finite difference
            C[:, i] = (tau_plus - self.data.qfrc_bias) / eps
        return C, g
    
    # ===== ON-DEMAND PHYSICS INTERFACE =====
    
    def get_mass_matrix(self):
        """Compute and return mass matrix on-demand."""
        M = np.zeros((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, self.data, M)
        return M

    def get_mass_matrix_inverse(self):
        """Compute and return mass matrix inverse on-demand"""
        M_inv = np.zeros((self.model.nv, self.model.nv))
        mujoco.mj_solveM(self.model, self.data, M_inv, np.eye(self.model.nv))
        return M_inv
    
    def get_site_position(self, site_name=None):
        """Get current position of a site"""
        if site_name is None:
            site_name = self.task_site_name
        site_id = self.model.site(site_name).id
        return self.data.site(site_id).xpos.copy()
        
    def _stacked_site_jacobian(self):
        """(3 k, nv) position Jacobians of the k task_site_names, stacked in order."""
        J = np.zeros((self.task_dim, self.model.nv))
        for i, name in enumerate(self.task_site_names):
            mujoco.mj_jacSite(self.model, self.data, J[3 * i:3 * i + 3], None, self.model.site(name).id)
        return J

    def get_jacobian(self, site_name=None):
        """Compute and return end-effector Jacobian on-demand"""
        if site_name is None and self.task_site_names:
            return self._stacked_site_jacobian()
        if site_name is None:
            site_name = self.task_site_name
        jac = np.zeros((6, self.model.nv))
        site_id = self.model.site(site_name).id
        mujoco.mj_jacSite(self.model, self.data, jac[:3], jac[3:], site_id)
        return jac[:self.task_dim, :]
        
    def get_jacobian_derivative(self, site_name=None, h=1e-6, J_precomputed=None):
        """Compute and return Jacobian derivative on-demand.

        Parameters
        ----------
        J_precomputed : ndarray of shape (task_dim, nv), optional
            If provided, skips the initial kinematics update and Jacobian computation
            inside compute_jacobian_derivative, saving ~2 mj_kinematics + 1 mj_jacSite
            calls. Pass the result of get_jacobian() when it was just computed.
        """
        if site_name is None and self.task_site_names:
            # several sites: the same forward difference as compute_jacobian_derivative, on the stacked Jacobian
            if J_precomputed is None:
                mujoco.mj_kinematics(self.model, self.data)
                mujoco.mj_comPos(self.model, self.data)
                J_precomputed = self._stacked_site_jacobian()
            qpos_backup = self.data.qpos.copy()
            mujoco.mj_integratePos(self.model, self.data.qpos, self.data.qvel, h)
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            Jh = self._stacked_site_jacobian()
            self.data.qpos[:] = qpos_backup
            return (Jh - J_precomputed) / h
        if site_name is None:
            site_name = self.task_site_name
        site_id = self.model.site(site_name).id
        dJ_dt = self.compute_jacobian_derivative(site_id, h, J_precomputed=J_precomputed)
        return dJ_dt[:self.task_dim, :]
        
    def get_joint_velocities(self):
        """Get current joint velocities"""
        return self.data.qvel.copy()
        
    def get_bias_forces(self):
        """Get bias forces (Coriolis + gravity)"""
        return self.data.qfrc_bias.copy()
        
    def compute_target_data(self, experiment, target):
        """Compute target position, velocities and task error"""
        mocap_name = "target"
        mocap_id = self.model.body(mocap_name).mocapid[0]
        site_name = self.task_site_name
        site_id = self.model.site(site_name).id
        m = self.task_dim
        
        # Update target position in simulation
        if experiment == 'tracking':
            self.data.mocap_pos[mocap_id] = target['pos']
            if m == 3:
                target_vel = target['vel']
                target_acc = target['acc']
            elif m == 6:
                target_vel = np.hstack([target['vel'], [0, 0, 0]])
                target_acc = np.hstack([target['acc'], [0, 0, 0]])
        else:  # experiment == 'set'
            self.data.mocap_pos[mocap_id] = target
            target_vel = np.zeros(m)
            target_acc = np.zeros(m)
            
        # Compute task error (twist)
        twist = np.zeros(m)
        twist[:3] = self.data.mocap_pos[mocap_id] - self.data.site(site_id).xpos
        twist[3:] = 0.0
        
        return target_vel, target_acc, twist
        
    def update_kinematics(self):
        """Update robot kinematics and COM"""
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        
    def step_simulation(self):
        """Advance simulation by one timestep"""
        mujoco.mj_step(self.model, self.data)
        
    def activation_to_ctrl(self, act_des):
        """Muscle excitation that brings the activation to act_des in one step.

        MuJoCo's muscle activation follows act' = (ctrl - act) / tau, with
        tau = tau_act (0.5 + 1.5 act) when rising and tau_deact / (0.5 + 1.5 act)
        when falling (hard switch, smoothing width 0), integrated with one Euler
        step. Solving act + dt (ctrl - act) / tau = act_des for ctrl and clipping
        to the excitation range gives the input; targets beyond one step's reach
        saturate.
        """
        m, d = self.model, self.data
        act = d.act[m.actuator_actadr].copy()
        tau_act, tau_deact = m.actuator_dynprm[:, 0], m.actuator_dynprm[:, 1]
        a = np.clip(act, 0.0, 1.0)
        tau = np.where(act_des > act, tau_act * (0.5 + 1.5 * a),
                       tau_deact / (0.5 + 1.5 * a))
        ctrl = act + tau * (act_des - act) / m.opt.timestep
        return np.clip(ctrl, self.lower_bounds, self.upper_bounds)

    def apply_control_input(self, u):
        """Apply control input to robot actuators"""
        if self.model_name in self.MUSCLE_ROBOTS:
            lb, ub = self.get_control_bounds()
            act_des = np.clip(u, lb, ub)
            self.data.ctrl[:] = (self.activation_to_ctrl(act_des)
                                 if self.invert_activation else act_des)
        elif self.model_name in self.TENDON_ROBOTS:
            self.data.ctrl[:] = np.clip(u, self.lower_bounds, self.upper_bounds)
        else:
            self.data.ctrl[:] = self.B_applied @ np.clip(u, self.lower_bounds, self.upper_bounds)
