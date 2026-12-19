"""ID-CLF-QP controller implementation."""

import time

import mujoco
import numpy as np
try:
    import daqp
except ImportError:  # Allow non-ID-CLF controllers to load without DAQP installed.
    daqp = None
from .base import BaseController, ControllerResult, pd_acceleration_reference

# DAQP singularity tolerance used when all (actuated + unactuated) ID rows are hard equalities.
FULL_ID_SING_TOL = 1e-14


class IDCLFQPController(BaseController):
    """
    Inverse Dynamics Control Lyapunov Function Quadratic Programming controller.
    
    This controller combines inverse dynamics with Control Lyapunov Functions (CLF)
    to ensure exponential convergence while respecting actuator constraints through
    quadratic programming optimization.
    
    Mathematical Formulation:
    ========================
    
    Task Space Dynamics:
        ẍ = J(q)q̈ + J̇(q)q̇
    
    where x ∈ ℝⁿ is the task space position, q ∈ ℝᵐ is joint space.
    
    Control Lyapunov Function:
        η = [-e; ė - ẋd]  ∈ ℝ²ⁿ
        V(η, q̇) = ηᵀPₑη + β/2 q̇ᵀM(q)q̇
    
    where e = xd - x is the task error and Pe > 0.
    
    CLF Constraint (including the kinetic-energy rate when β > 0):
        V̇ = ηᵀ(FᵀPₑ + PₑF)η
             + 2ηᵀPₑG(J(q)q̈ + J̇(q)q̇ - ẍd) + β Ṫ
             ≤ -γV + δ
    
    where F, G are system matrices, γ = 1/e > 0 is the convergence rate,
    and δ ≥ 0 is a relaxation variable.
    
    Optimization Problem:
        minimize: ‖J(q)q̈ + J̇(q)q̇ - μd‖² + λq‖q̈‖² + λu‖u‖² + λδ‖δ‖² + λs‖s‖²
        subject to: V̇(η) ≤ -γV(η) + δ
                   Mq̈ + C(q,q̇) + g(q) + τp = Bu + s  (inverse dynamics, actuated rows)
                   umin ≤ u ≤ umax                   (actuator limits)

    The actuated-row slack s is optional (robot.act_slack = λs > 0; 0 or unset = off, s = 0). Without it, when an
    actuator limit is active the QP can only meet the task term with accelerations that need torque the inputs cannot
    give, so it plans motion the robot will not make. With it, the QP may fall short of the torque it plans for, at a
    cost λs‖s‖²: the limit then clips the torque inside the QP, as impedance control clips its input afterwards.
    
    where μd = ẍd + Kp*e + Kd*(ẋd - ẋ) is the desired task acceleration.
    
    Parameters:
    -----------
    robot : Robot
        Robot instance providing physics interface and configuration
    target_vel : np.ndarray
        Desired task space velocity ẋd
    target_acc : np.ndarray  
        Desired task space acceleration ẍd
    twist : np.ndarray
        Current task space error e = xd - x
    previous_solution : dict, optional
        Warm start solution from previous timestep
        
    Returns:
    --------
    ControllerResult
        Contains task error, control input, Lyapunov value, and solution cache
        
    References:
    -----------
    [1] Ames et al. "Control Lyapunov Function Based Quadratic Programs for Safety 
        Critical Systems." IEEE TAC, 2017.
    [2] Nguyen & Sreenath. "Exponential Control Barrier Functions for Enforcing High 
        Relative-Degree Safety-Critical Constraints." ACC, 2016.
    """
    
    def __init__(self, beta=None, full_id=None):
        """Initialize the DAQP controller.

        Parameters
        ----------
        beta : float or None, optional
            Weight on joint kinetic energy in the CLF,
            ``V = V_task + beta * 0.5 * dq.T @ M @ dq``.  If omitted, uses
            the robot-specific ``robot.beta`` value (or zero if unavailable).
            An explicit value overrides the robot configuration.
        full_id : bool or None, optional
            If True, enforce all nv rows of the transformed inverse dynamics
            ``Mbar T qdd + hbar = Bbar u`` (Mbar = T^-T M T^-1, hbar = T^-T h,
            Bbar = T^-T B) as hard equalities, i.e. the full ID of the reduced
            (actuated/unactuated) model.  If False, only the nu actuated rows
            are enforced (relaxed ID).  If omitted, uses ``robot.full_id``
            (default False).
        """
        if beta is not None and (not np.isfinite(beta) or beta < 0):
            raise ValueError("beta must be finite and nonnegative")
        self.beta = None if beta is None else float(beta)
        self.full_id = None if full_id is None else bool(full_id)

    def __call__(self, robot, target_vel, target_acc, twist, previous_solution=None):
        """ID-CLF-QP controller using on-demand robot physics interface."""
        if daqp is None:
            raise RuntimeError("DAQP is required for ID-CLF-QP; install daqp.")
        beta = float(getattr(robot, 'beta', 0.0) if self.beta is None else self.beta)
        if not np.isfinite(beta) or beta < 0:
            raise ValueError("robot.beta must be finite and nonnegative")

        # Update input matrix for dynamic robots
        t_ctrl_start = time.time()
        robot.update_input_matrix()

        # Get physics data on-demand
        M     = robot.get_mass_matrix()
        jac   = robot.get_jacobian()
        dJ_dt = robot.get_jacobian_derivative(J_precomputed=jac)  # skip redundant kinematics
        dq    = robot.get_joint_velocities()
        h     = robot.get_bias_forces() + robot.get_passive_forces()

        Pe  = robot.Pe
        eps = robot.e   # CLF convergence parameter (renamed to avoid shadowing except clause)
        nu  = robot.nu

        eta    = np.concatenate((-twist, jac @ dq - target_vel), axis=0)
        mu_des = pd_acceleration_reference(
            target_acc, twist, target_vel, jac @ dq, robot.Kp, robot.Kd)
        task_V = float(eta.T @ Pe @ eta)
        kinetic_energy = 0.5 * float(dq @ M @ dq)
        V = task_V + beta * kinetic_energy

        # Task-space CLF terms; robot.PeG and robot.FTPe_PeF are cached.
        eta_T_PeG = eta @ robot.PeG                                             # (task_dim,)
        clf_coeff = 2.0 * eta_T_PeG @ jac                                      # (nv,)
        clf_const = float(eta @ robot.FTPe_PeF @ eta
                          + 2.0 * eta_T_PeG @ (dJ_dt @ dq - target_acc))

        # Kinetic-energy rate in terms of u (previous version):
        #   beta qdot' (B u + passive + constraint + applied - gravity)
        clf_u_coeff = np.zeros(nu)
        if beta > 0.0:
            data = robot.data
            passive_force = data.qfrc_passive.copy()
            applied_force = data.qfrc_applied.copy()
            # The kinetic-energy rate must carry the power of every non-actuator force the plant
            # feels, so constraint forces (joint limits, contacts) are always included here,
            # independent of robot.include_constraint_forces (which only decides whether the
            # ID constraint's h models them).
            constraint_force = data.qfrc_constraint.copy()
            qvel = data.qvel.copy()
            data.qvel[:] = 0.0
            mujoco.mj_forward(robot.model, data)
            gravity_gradient = data.qfrc_bias.copy()
            data.qvel[:] = qvel
            mujoco.mj_forward(robot.model, data)
        
            B = robot.B.copy()
            clf_u_coeff = beta * (dq @ B)
            clf_const += beta * float(dq @ (passive_force + constraint_force + applied_force - gravity_gradient))
            # Actuator force that does not scale with u (the passive muscle force); zero otherwise.
            clf_const += beta * float(dq @ robot.actuator_bias_torque)
        clf_rhs_val = -V / eps - clf_const

        # Transformed inverse dynamics
        Mbar = robot.TinvT @ M @ robot.Tinv
        hbar = robot.TinvT @ h
        Bbar = robot.TinvT @ robot.B

        # r_theta = Mbar @ robot.T @ qdd + hbar - Bbar @ u
        # Relaxed ID: only the nu actuated rows are equalities. The dropped (unactuated) rows
        # xi = (Mbar T qdd + hbar - Bbar u)[nu:] are not constraints; robot.reg_unact
        # soft-penalizes them in the cost below.
        # Full ID: all nv rows are equalities. Bbar = [I; 0], so the unactuated rows
        # (Mbar T qdd + hbar)[nu:] = 0 constrain qdd alone, and qdd is then fixed by u.
        full_id = bool(getattr(robot, 'full_id', False) if self.full_id is None else self.full_id)
        # Relaxed ID keeps the actuated rows: nu when underactuated, all nv when fully actuated
        # (nu >= nv, e.g. redundant muscles), where it coincides with full ID.
        n_dyn = robot.model.nv if full_id else robot.n_act
        dynamics_matrix = (Mbar @ robot.T)[:n_dyn, :]
        dynamics_input = Bbar[:n_dyn, :]
        dynamics_offset = hbar[:n_dyn]
        lb, ub = robot.get_control_bounds()

        # DAQP solves 1/2 z' H z + g' z subject to A z <= b,
        # with inverse-dynamics rows represented as equalities.
        nq, nv = robot.model.nq, robot.model.nv
        if nq != nv:
            raise ValueError("ID-CLF-QP currently requires nq == nv")
        i_qdd = slice(0, nv)
        i_u = slice(nv, nv + nu)
        i_dl = nv + nu
        # Optional slack on the actuated rows: B+ (M qdd + h) - u = s (in the transformed coordinates), cost
        # act_slack ||s||^2. See the class docstring.
        act_slack = float(getattr(robot, 'act_slack', 0.0) or 0.0)
        n_s = robot.n_act if act_slack > 0.0 else 0
        i_s = slice(nv + nu + 1, nv + nu + 1 + n_s)
        nvar = nv + nu + 1 + n_s

        H = np.zeros((nvar, nvar), dtype=np.float64)
        g = np.zeros(nvar, dtype=np.float64)
        task_offset = dJ_dt @ dq - mu_des
        H[i_qdd, i_qdd] = 2.0 * robot.reg_qdd * np.eye(nv)
        task_acc_weight = float(robot.reg_task_acc)
        H[i_qdd, i_qdd] += 2.0 * task_acc_weight * (jac.T @ jac)
        g[i_qdd] = 2.0 * task_acc_weight * (jac.T @ task_offset)
        H[i_u, i_u] = 2.0 * robot.reg_u * np.eye(nu)
        H[i_dl, i_dl] = 2.0 * robot.reg_dl
        if n_s:
            H[i_s, i_s] = 2.0 * act_slack * np.eye(n_s)
        # Soft unactuated dynamics. With the actuated rows enforced, the virtual force is
        # r = M qdd + h - B u = T[nu:]' xi, with xi the dropped rows above, and the
        # planned-minus-physical acceleration is
        #   qdd - M^-1 (B u - h) = M^-1 r = M^-1 T[nu:]' xi.
        # Penalty: reg_unact ||qdd - M^-1 (B u - h)||^2, i.e. the dropped rows weighted by M^-1 T[nu:]'.
        # It bounds the CLF gap, |Vdot_phys - Vdot_cert| <= |clf_coeff| |qdd - qdd_phys|, and has the
        # units of reg_qdd. Penalizing |xi|^2 itself is badly scaled (it barely weights the light modes),
        # and the projected form M^-1 T[nu:]' xi makes DAQP report infeasibility on the Finger for
        # reg_unact >= 100; this full-mismatch form equals it on the feasible set and solves reliably.
        # reg_unact = 0 is the relaxed controller; reg_unact -> inf approaches full ID with delta.
        # With full_id the unactuated rows hold exactly, so this penalty is identically zero.
        reg_unact = float(getattr(robot, 'reg_unact', 0.0))
        unact_form = getattr(robot, 'unact_penalty_form', 'accel')
        if reg_unact > 0.0 and not full_id and unact_form == 'rows':
            # Paper form: reg_unact ||Mbar_u T qdd + hbar_u||^2 on the dropped rows xi themselves
            # (Bbar_u = 0, so u does not enter). The actuated rows stay hard equalities.
            Mu_T = (Mbar @ robot.T)[nu:, :]
            hu = hbar[nu:]
            H[i_qdd, i_qdd] += 2.0 * reg_unact * (Mu_T.T @ Mu_T)
            g[i_qdd] += 2.0 * reg_unact * (Mu_T.T @ hu)
        elif reg_unact > 0.0 and not full_id:
            i_qu = slice(0, nv + nu)
            Minv_B = np.linalg.solve(M, robot.B)
            R_unact = np.hstack((np.eye(nv), -Minv_B))       # qdd - qdd_phys = R_unact [qdd; u] + r_unact
            r_unact = np.linalg.solve(M, h)
            H[i_qu, i_qu] += 2.0 * reg_unact * (R_unact.T @ R_unact)
            g[i_qu] += 2.0 * reg_unact * (R_unact.T @ r_unact)

        clf_row = 0
        dyn_rows = slice(1, 1 + n_dyn)
        upper_rows = slice(1 + n_dyn, 1 + n_dyn + nu)
        lower_rows = slice(1 + n_dyn + nu, 1 + n_dyn + 2 * nu)
        A = np.zeros((1 + n_dyn + 2 * nu, nvar), dtype=np.float64)
        b = np.empty(A.shape[0], dtype=np.float64)
        if getattr(robot, 'use_clf', True):
            A[clf_row, i_qdd] = clf_coeff
            A[clf_row, i_u] = clf_u_coeff
            A[clf_row, i_dl] = -1.0
            b[clf_row] = clf_rhs_val
        else:
            # Ablation (robot.use_clf = False): the CLF row is dropped. It is kept as an always-inactive row (zero
            # coefficients, infinite bound) so the QP's layout is unchanged; delta then appears only in the cost and is 0.
            b[clf_row] = 1e20
        A[dyn_rows, i_qdd] = dynamics_matrix
        A[dyn_rows, i_u] = -dynamics_input
        if n_s:
            A[1:1 + n_s, i_s] = -np.eye(n_s)      # the first n_act dynamics rows are the actuated ones
        b[dyn_rows] = -dynamics_offset
        A[upper_rows, i_u] = np.eye(nu)
        b[upper_rows] = ub
        A[lower_rows, i_u] = -np.eye(nu)
        b[lower_rows] = -lb
        row_lower = np.full(A.shape[0], -1e30, dtype=np.float64)
        row_lower[dyn_rows] = b[dyn_rows]
        sense = np.zeros(A.shape[0], dtype=np.intc)
        sense[dyn_rows] = 5  # DAQP equality constraint
        solve_options = {}
        if n_dyn == nv:
            # All nv rows are equalities: full ID, or a fully actuated robot (the muscle finger,
            # where M ~ 1e-2 sits beside B ~ 1e2 in the same rows).
            # The unactuated rows of Mbar T are tiny on light links (row norms ~1e-5 on the tendon
            # arm), so DAQP's default singularity tolerance (3.7e-11) rejects feasible active sets
            # and reports infeasibility. A tighter tolerance keeps the exact equalities solvable.
            solve_options["sing_tol"] = FULL_ID_SING_TOL
        if previous_solution is not None:
            try:
                solve_options["primal_start"] = np.concatenate((
                    np.asarray(previous_solution["qdd"], dtype=np.float64),
                    np.asarray(previous_solution["u"], dtype=np.float64),
                    np.asarray(previous_solution["dl"], dtype=np.float64),
                    np.asarray(previous_solution.get("s", np.zeros(n_s)), dtype=np.float64).reshape(-1)[:n_s]
                    if n_s else np.zeros(0),
                ))
                if solve_options["primal_start"].shape[0] != nvar:
                    del solve_options["primal_start"]
            except (KeyError, TypeError, ValueError):
                pass

        try:
            z, _, exitflag, _ = daqp.solve(
                np.ascontiguousarray(H), np.ascontiguousarray(g),
                np.ascontiguousarray(A), np.ascontiguousarray(b),
                row_lower, sense, **solve_options)
            t_ctrl = time.time() - t_ctrl_start
            if exitflag >= 1 and z is not None:
                qdd = z[i_qdd]
                u_val = np.clip(z[i_u], lb, ub)
                robot.apply_control_input(u_val)
                return ControllerResult(
                    task_error=np.linalg.norm(twist[:3]),
                    control_input=u_val.copy(),
                    lyapunov_value=V,
                    previous_solution={
                        'u': u_val.copy(), 'qdd': qdd.copy(),
                        'dl': np.array([z[i_dl]]), 's': z[i_s].copy(), 'task_V': task_V,
                        'joint_kinetic_energy': kinetic_energy,
                    },
                    t_ctrl=t_ctrl,
                )
            print(f"DAQP did not find an optimum (exit flag {exitflag}); applying zero input")
        except Exception as exc:
            t_ctrl = time.time() - t_ctrl_start
            print(f"DAQP solve failed: {exc}; applying zero input")
            return ControllerResult(
                task_error=np.linalg.norm(twist[:3]),
                control_input=np.zeros(nu), lyapunov_value=V,
                previous_solution=previous_solution, t_ctrl=t_ctrl)

        return ControllerResult(
            task_error=np.linalg.norm(twist[:3]),
            control_input=np.zeros(nu), lyapunov_value=V,
            previous_solution=previous_solution, t_ctrl=t_ctrl)


