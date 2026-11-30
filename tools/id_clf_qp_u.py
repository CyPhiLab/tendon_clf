#!/usr/bin/env python3
"""Standalone ID-CLF-QP in the inputs only (qdd eliminated through the full dynamics).

Usage (from anywhere):
    python tools/id_clf_qp_u.py --robot spirob_horz [--experiment sequence] [--constraint-forces] [--no-save]

Kept out of controllers/ and run.py on purpose: this is an experiment, not one of the benchmarked
controllers. It reuses robot.py and utils.simulate_model unchanged by handing simulate_model this
controller in place of IDCLFQPController, so the robot gets the same ID-CLF-QP gains and weights
(plus OVERRIDES below) and the CSV gets the same columns, including lyapunov_V.
Results go to results/<robot>/id_clf_qp_u/<experiment>_id_clf_qp_u.csv.

Formulation. The full dynamics M qdd + h = B u give qdd as an affine function of u,

    qdd(u) = A_q u + b_q,      A_q = M^{-1} B,   b_q = -M^{-1} h,

so the QP is over z = [u; delta] only:

    minimize   reg_u ||u||^2 + reg_dl delta^2
               (the task-acceleration and reg_qdd terms of IDCLFQPController are commented out)
    subject to Vdot(u) <= -V / e + delta       (CLF along the true closed loop)
               u_min <= u <= u_max

with V, mu_d and the CLF terms computed as in controllers/id_clf_qp.py. Unlike that controller,
the unactuated rows of the dynamics are enforced, so Vdot is the rate along the dynamics the plant
follows, up to model error in h and B.

What we found (sequence runs, Nov 2026):
  - SpiRob (exact model): the CLF decrease at e = 0.03 is out of reach of the input bounds on most
    steps of holds 2-4 (all inputs saturate, delta absorbs it); ~80 mm steady-state error.
  - Helix / Finger: M is badly conditioned (sigma_min ~ 2.7e-6 / 1.5e-6), so M^{-1} B is huge and
    the model predicts a large instantaneous V decrease from a tiny u. On the Helix the CLF is met
    with |u| <= 0.12 (bound 25) and the robot does not move (~400 mm error). Adding the constraint
    forces to h does not change this.
  Ideas not tried yet: regularise M (M + lambda I or armature), a discrete-time CLF on
  qdot+ = qdot + dt qdd(u), or a small task / reg_qdd term back in the cost.

INVESTIGATION: why does full ID fail even on the 4-DOF Finger?
  - The models are integrated with implicitfast, which solves (M + dt D) qdd = f each step. The
    Finger's lightest inertia mode has M/D ~ 1.5e-4 s, far below dt = 5 ms, so the continuous
    prediction M^{-1}(B u - h) is off by ~90x from the acceleration the simulator actually applies;
    (M + dt D)^{-1}(B u - h) matches it to machine precision. Full ID trusts that prediction in every
    direction; the original controller never inverts M (its free unactuated qdd absorbs the error).
  - Finger, sequence, robot.py weights (--no-overrides), constraint forces on:
        CLF only, M            108, 104, 2.7, 54, 136 mm   (855 DAQP failures)
        CLF only, M + dt D     1.2, 1.0, 2.6, 1.2, 1.2 mm
        + task cost, M         113, 93, 0.3, 54, 136 mm
        + task cost, M + dt D  0.09, 0.12, 0.06, 0.05, 0.08 mm, all rates < 0.25 mm/s
    (--implicit-mass --task-cost; better than the original id_clf_qp on the Finger.)
    Without constraint forces only P4 changes (0.87 mm); beta = 0 changes nothing.
  - Helix: robot.py's passive_sign = +1 puts qfrc_passive into h with the wrong sign (MuJoCo:
    M qdd = B u + qfrc_passive + qfrc_constraint - qfrc_bias). With MuJoCo's forces and M + dt D the
    prediction is exact. But: the original id_clf_qp with the sign fixed tracks far worse (100-218 mm,
    oscillating), i.e. it relies on the wrong sign as extra damping; full ID with the sign fixed and
    M + dt D diverges (t ~ 21 s; ~0.2 s with constraint forces); with the old sign it sits ~320 mm off.
  - SpiRob: armature makes M well conditioned (M/D ~ 7e-3 s > dt); the continuous prediction is
    within ~2%, so its failure has another cause (CLF decrease out of reach of the input bounds).

INVESTIGATION: why does SpiRob succeed with only the actuated dynamics? (sequence, robot.py weights)
    A  original: actuated rows + relaxed CLF + PD cost     0.21, 0.16, 0.25, 0.15, 0.04 mm
    C  original without CLF (reg_dl = 1e-9)                2.7, 189, 176, 211, 216 mm (settled)
    D  full ID + PD cost, no CLF (--task-cost --no-clf)    232, 207, 172, 207, 232 mm (settled)
    E  full ID + PD cost + CLF, e = 0.03                   8.0, 81, 90, 82, 49 mm
       same, e = 0.3                                       10.7, 74, 52, 57, 48 mm
       same, reg_u / 100                                   8.3, 81, 80, 82, 48 mm
  With these weights the PD cost alone does not reach the targets in either formulation (C, D):
  on SpiRob the CLF row is what drives convergence. The relaxed CLF can always be met through the
  free unactuated qdd (the virtual force N_B xi), so it acts as a hard, high-gain demand on the
  planned task acceleration, and u = B^+(M qdd + h) applies its actuated part. The physical CLF is
  out of reach of the input bounds (A_y = J M^{-1} B has singular values 50 / 13.5 / 4.8; the static
  gain J K^{-1} B has 13 / 2.2 / 0.012), so delta absorbs the violation and inputs saturate.
  (Correction, from logging along the original run: the relaxed CLF is NOT met through xi either;
  the plan reaches only 7-9 % of the required decrease V/e and delta covers the rest. The physical
  Vdot is ~40-65 % of the planned one and matches the finite-difference Vdot: V decays at roughly
  0.035-0.058 V/e, ~1.2-1.9 1/s instead of 33 1/s, and not monotonically.)

INVESTIGATION: is the original QP just the closed-form law of ClosedFormRelaxedLaw? (SpiRob)
  --closed-form compare (along the original's own trajectory):
    u* equals DAQP's u to 1e-13..1e-16 (median) on every step where no input bound is active; bounds
    are active on 0.1-9 % of steps (switch transients), where they differ by up to 94 %.
    Size of the parts of u (median): static B^+ h ~ 0.43-0.59, PD + reg ~ 1e-4, CLF-task ~ 1e-5..4e-3,
    CLF-damping ~ 2e-5..5e-3. Away from the switches the input is almost all static compensation of the
    current configuration plus small corrections.
  --closed-form run (the law in closed loop, u clipped to the bounds instead of the QP's active set):
    134, 177, 205, 177, 134 mm; lambda ~ 500-600, CLF-task part ~25 >> the bounds, u at a bound 100 %.
  So the unsaturated law is exactly the QP, but how the QP handles the input bounds during the
  transients (re-optimising with the bound active rather than clipping) is essential.

ANSWER (SpiRob; scripts in tools/relaxed_id_analysis/, run with the repo venv python)
  Why does full ID, the "more valid" formulation, do worse, and why do the actuated-only constraint
  and relaxed CLF work?
  1. The tip position of SpiRob is a NON-MINIMUM-PHASE output (zeros_nofric.py, friction-free model
     so the linearisation is smooth): the zero dynamics have exactly one unstable, real eigenvalue,
     s = +23.6 / +53.9 / +23.1 / +23.6 1/s at the four set points, and the linear step response shows
     the inverse response (output goes + for ~50 ms, then large -).
  2. Full ID chooses u so the PHYSICAL tip acceleration follows the PD reference, i.e. it is a
     (regularised) inversion of the true dynamics, and inversion pulls a closed-loop pole onto that
     zero: the most unstable pole is real and moves +0.25, 0.75, 2.1, 5.4, 11.9 1/s for task weight
     0.05 ... 500 (locus_w.py); near-exact inversion blows up in ~0.5 s (5 -> 60 mm, internal
     velocity x300-1500; inversion_test.py); started exactly at the target, every full-ID variant
     drifts away (hold_test.py). Friction, constraint forces, implicit mass, gains, reg_u and the
     control rate do not change this (all tested).
  3. The physical CLF adds a second limit: the decrease V/e is out of reach of 3 bounded inputs on
     most steps, so delta absorbs it and the inputs saturate (~80 mm, robust to e, Kp, w, reg_u).
  4. The relaxed controller never inverts the true dynamics: it plans qdd for a virtually fully
     actuated robot and applies only u = B^+(M qdd* + h). Its linearised loop has no real divergent
     mode; its weakly unstable modes are oscillatory (+0.33 +-6j at the paper weights; dl_poles.py),
     and the relaxed CLF (gain lambda = 2 rho delta, growing with V) bounds them: friction-free, from
     the target, with CLF max error 0.21 mm over 20 s, without CLF 0.06 -> 8.5 mm (bound_test.py).
     It tracks to <= 0.7 mm for Kp 20-2000 and task weight 0.05-50 and down to a 100 Hz control rate.
  5. Zero steady-state error comes from re-cancelling the actuated generalized force B^+ h(q) at every
     step, including SpiRob's tendon friction (frictionloss 2.5): freezing h -> ~3 mm offset
     (step_test.py), dropping the friction term -> ~5 mm; no friction in the model -> 0.03-0.09 mm.
     The relaxed input is exactly insensitive to unactuated forces (2.8e-16), while 81 % of full ID's
     sensitivity to h is in unactuated directions, 7x larger on the lightest modes (mode_gain.py).
  On the Finger the story is different: there full ID fails only because its continuous-time
  prediction ignores the implicit integrator (M vs M + dt D); with --implicit-mass it beats the relaxed
  controller. The Helix result is confounded by robot.py's passive_sign = +1 (wrong sign).

PROOF CHECKS (tools/relaxed_id_analysis/manifold_checks.py HOLD [w]; friction-free SpiRob, bounds inactive)
  u = B^+ h + u_corr; manifold R(q) = (I - P_B) h(q, 0) = 0.
  - manifold has dimension 3 (3 singular values of dR/dq <= 1e-4 x the largest) at all set points;
    transverse loop (u_corr = 0) exponentially stable, max Re -0.31..-0.35 1/s; transverse stiffness
    eigenvalues positive everywhere, its symmetric part not positive definite at P1 (-6.8e-4).
  - the manifold is NOT neutral: cancellation leaves a small sign-indefinite tangent stiffness (real
    pairs +-sigma, sigma up to 0.67 1/s), so the slow eigenvalues do not scale with the correction gain
    and the regular small-gain singular-perturbation argument does not apply as is.
  - equilibria are isolated at the target: d u_corr/dq on the tangent (smallest singular value
    0.0015-0.014) and J T (0.029-0.039) are nonsingular at all set points and both weights.
  - paper weights (w = 0.5): unstable for every correction scale alpha in [1e-3, 3] at all four set
    points (alpha = 1: +0.23, +0.40, +0.04, +0.63 1/s) -> no asymptotic-stability proof possible there.
  - w = 0.05: the configured controller (alpha = 1) is locally exponentially stable at all four set
    points (max Re -0.285, -0.114, -0.0044, -0.346 1/s); at P3 the margin is thin and there is an
    unstable window alpha in (0.011, ~0.6). Sequence with w = 0.05: 0.19-0.66 mm.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import daqp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import robot as robot_mod                                   # noqa: E402
import utils                                                # noqa: E402
from controllers.base import ControllerResult, pd_acceleration_reference  # noqa: E402

# Per-robot parameter overrides for this controller, applied after robot.py's id_clf_qp config.
# (The Finger values were the id_clf_qp_u block in robot.py.)
OVERRIDES = {
    'tendon': dict(e=0.1, reg_u=0.01, beta=0.0, reg_dl=1000),
    'helix': {},
    'spirob_horz': {},
}


class IDCLFQPUController:
    """ID-CLF-QP with the full dynamics substituted: the QP is over [u; delta] only."""

    def __init__(self, beta=None, implicit_mass=False, task_cost=False, use_clf=True):
        if beta is not None and (not np.isfinite(beta) or beta < 0):
            raise ValueError("beta must be finite and nonnegative")
        self.beta = None if beta is None else float(beta)
        # implicit_mass: predict qdd with M + dt*D instead of M, the matrix MuJoCo's implicit(fast)
        # integrator actually inverts each step (D = joint damping); see INVESTIGATION below
        self.implicit_mass = implicit_mass
        # task_cost: put the task-acceleration (PD) and reg_qdd terms back in the cost
        self.task_cost = task_cost
        # use_clf=False drops the CLF row (delta then stays 0): PD-only full ID
        self.use_clf = use_clf

    def __call__(self, robot, target_vel, target_acc, twist, previous_solution=None):
        beta = float(getattr(robot, 'beta', 0.0) if self.beta is None else self.beta)

        t_ctrl_start = time.time()
        if not np.any(robot.get_mass_matrix()):
            # first step: MuJoCo has not filled the mass matrix yet (no mj_forward so far)
            mujoco.mj_forward(robot.model, robot.data)
        robot.update_input_matrix()

        M     = robot.get_mass_matrix()
        jac   = robot.get_jacobian()
        dJ_dt = robot.get_jacobian_derivative(J_precomputed=jac)
        dq    = robot.get_joint_velocities()
        h     = robot.get_bias_forces() + robot.get_passive_forces()
        B     = robot.B.copy()

        Pe  = robot.Pe
        eps = robot.e
        nu  = robot.nu

        eta    = np.concatenate((-twist, jac @ dq - target_vel), axis=0)
        mu_des = pd_acceleration_reference(
            target_acc, twist, target_vel, jac @ dq, robot.Kp, robot.Kd)
        task_V = float(eta.T @ Pe @ eta)
        kinetic_energy = 0.5 * float(dq @ M @ dq)
        V = task_V + beta * kinetic_energy

        # Task-space CLF terms (as IDCLFQPController): Vdot_task = clf_coeff . qdd + clf_const
        eta_T_PeG = eta @ robot.PeG
        clf_coeff = 2.0 * eta_T_PeG @ jac
        clf_const = float(eta @ robot.FTPe_PeF @ eta
                          + 2.0 * eta_T_PeG @ (dJ_dt @ dq - target_acc))

        # Kinetic-energy rate (as IDCLFQPController): beta qdot' (B u + passive + constraint
        # + applied - gravity); already linear in u
        clf_u_coeff = np.zeros(nu)
        if beta > 0.0:
            data = robot.data
            passive_force = data.qfrc_passive.copy()
            constraint_force = data.qfrc_constraint.copy()
            applied_force = data.qfrc_applied.copy()
            actuator_velocity = data.actuator_velocity.copy()
            qvel = data.qvel.copy()
            data.qvel[:] = 0.0
            mujoco.mj_forward(robot.model, data)
            gravity_gradient = data.qfrc_bias.copy()
            data.qvel[:] = qvel
            mujoco.mj_forward(robot.model, data)


            clf_u_coeff = beta * (dq @ B)
            clf_const += beta * float(
                dq @ (passive_force + constraint_force + applied_force
                      - gravity_gradient))

        # Forward dynamics: qdd(u) = A_q u + b_q
        M_pred = M
        if self.implicit_mass:
            M_pred = M + robot.model.opt.timestep * np.diag(robot.model.dof_damping)
        sol = np.linalg.solve(M_pred, np.column_stack((B, h)))
        A_q = sol[:, :nu]          # M^{-1} B
        b_q = -sol[:, nu]          # -M^{-1} h

        lb, ub = robot.get_control_bounds()

        # DAQP over z = [u; delta]: 1/2 z' H z + g' z
        i_u = slice(0, nu)
        i_dl = nu
        nvar = nu + 1
        H = np.zeros((nvar, nvar), dtype=np.float64)
        g = np.zeros(nvar, dtype=np.float64)

        # Task-acceleration and qdd terms (off: the cost is reg_u ||u||^2 + reg_dl delta^2 only)
        # w_task = float(robot.reg_task_acc)
        # JA = jac @ A_q
        # r_task = jac @ b_q + dJ_dt @ dq - mu_des
        # H[i_u, i_u] = (2.0 * w_task * (JA.T @ JA)
        #                + 2.0 * robot.reg_qdd * (A_q.T @ A_q)
        #                + 2.0 * robot.reg_u * np.eye(nu))
        # g[i_u] = 2.0 * w_task * (JA.T @ r_task) + 2.0 * robot.reg_qdd * (A_q.T @ b_q)
        H[i_u, i_u] = 2.0 * robot.reg_u * np.eye(nu)
        if self.task_cost:
            w_task = float(robot.reg_task_acc)
            JA = jac @ A_q
            r_task = jac @ b_q + dJ_dt @ dq - mu_des
            H[i_u, i_u] += 2.0 * w_task * (JA.T @ JA) + 2.0 * robot.reg_qdd * (A_q.T @ A_q)
            g[i_u] = 2.0 * w_task * (JA.T @ r_task) + 2.0 * robot.reg_qdd * (A_q.T @ b_q)
        H[i_dl, i_dl] = 2.0 * robot.reg_dl
        H = 0.5 * (H + H.T)

        # Row 0: CLF, (clf_u_coeff + clf_coeff A_q) u - delta <= -V/e - clf_const - clf_coeff b_q
        # Rows 1..nu: lb <= u <= ub (two-sided)
        A = np.zeros((1 + nu, nvar), dtype=np.float64)
        A[0, i_u] = clf_u_coeff + clf_coeff @ A_q
        A[0, i_dl] = -1.0
        A[1:, i_u] = np.eye(nu)
        b_upper = np.r_[-V / eps - clf_const - float(clf_coeff @ b_q), ub]
        b_lower = np.r_[-1e30, lb]
        if not self.use_clf:
            A[0, :] = 0.0
            b_upper[0] = 1e30
        sense = np.zeros(A.shape[0], dtype=np.intc)

        solve_options = {}
        if previous_solution is not None:
            try:
                solve_options["primal_start"] = np.concatenate((
                    np.asarray(previous_solution["u"], dtype=np.float64),
                    np.asarray(previous_solution["dl"], dtype=np.float64)))
            except (KeyError, TypeError, ValueError):
                pass

        try:
            z, _, exitflag, _ = daqp.solve(
                np.ascontiguousarray(H), np.ascontiguousarray(g),
                np.ascontiguousarray(A), np.ascontiguousarray(b_upper),
                np.ascontiguousarray(b_lower), sense, **solve_options)
            t_ctrl = time.time() - t_ctrl_start
            if exitflag >= 1 and z is not None:
                u_val = np.clip(z[i_u], lb, ub)
                robot.apply_control_input(u_val)
                return ControllerResult(
                    task_error=np.linalg.norm(twist[:3]),
                    control_input=u_val.copy(),
                    lyapunov_value=V,
                    previous_solution={
                        'u': u_val.copy(), 'qdd': A_q @ u_val + b_q,
                        'dl': np.array([z[i_dl]]), 'task_V': task_V,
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


class ClosedFormRelaxedLaw:
    """Closed-form (KKT) solution of the ORIGINAL id_clf_qp QP, ignoring the input-bound rows.

    Drop-in for daqp.solve inside controllers.id_clf_qp. The QP there is over z = [qdd; u; delta]
    with the nu actuated dynamics rows as equalities, so u = E qdd + c with E = Di^{-1} Dm,
    c = Di^{-1} do (Di = I here: u = B^+ (M qdd + h)). With z = Z qdd + z0 + delta e_delta the
    reduced problem is min 1/2 qdd' Hr qdd + gr' qdd + 1/2 h_d delta^2  s.t.  a' qdd - delta <= s,
    whose solution is
        qdd0   = -Hr^{-1} gr                                       (PD + regularisation optimum)
        lambda = max(0, a' qdd0 - s) / (a' Hr^{-1} a + 1/h_d),     delta = lambda / h_d   (= lambda / 2 rho)
        qdd*   = qdd0 - lambda Hr^{-1} a
        u*     = c + E qdd0 - lambda E Hr^{-1} a_q - lambda E Hr^{-1} E' a_u
                 (static | PD + reg | CLF on the task (eta) | CLF on the actuator velocity (beta))
    where a = a_q + E' a_u splits the CLF row into its qdd part and its u part.

    mode 'compare': returns DAQP's solution and records how far u* is from it.
    mode 'run':     returns the closed-form solution (the controller then clips u to its bounds).
    """

    def __init__(self, mode, robots):
        self.mode = mode
        self.robots = robots          # filled by the Robot subclass in main(); for the time stamp
        self.rec = []

    def solve(self, H, g, A, b, bl, sense, **kw):
        eq = np.nonzero(sense == 5)[0]
        nu = len(eq)
        nvar = H.shape[0]
        nv = nvar - nu - 1
        iq, iu, idl = slice(0, nv), slice(nv, nv + nu), nv + nu
        Dm, Di, do = A[eq, iq], -A[eq, iu], -b[eq]                # Dm qdd - Di u = -do
        E = np.linalg.solve(Di, Dm)
        c = np.linalg.solve(Di, do)
        Z = np.vstack((np.eye(nv), E, np.zeros((1, nv))))
        z0 = np.r_[np.zeros(nv), c, 0.0]
        Hr = Z.T @ H @ Z
        gr = Z.T @ (H @ z0 + g)
        h_d = H[idl, idl]
        a_q, a_u = A[0, iq], A[0, iu]
        a = a_q + E.T @ a_u
        s = b[0] - A[0] @ z0
        qdd0 = -np.linalg.solve(Hr, gr)
        Hr_a = np.linalg.solve(Hr, a)
        lam = max(0.0, (a @ qdd0 - s) / (a @ Hr_a + 1.0 / h_d))
        qdd = qdd0 - lam * Hr_a
        u_static, u_pd = c, E @ qdd0
        u_clf_task = -lam * E @ np.linalg.solve(Hr, a_q)
        u_clf_damp = -lam * E @ np.linalg.solve(Hr, E.T @ a_u)
        u_cf = u_static + u_pd + u_clf_task + u_clf_damp
        z_cf = np.r_[qdd, u_cf, lam / h_d]

        # input-bound rows follow the equalities: u <= ub, then -u <= -lb
        ub, lb = b[1 + nu:1 + 2 * nu], -b[1 + 2 * nu:1 + 3 * nu]
        t = self.robots[0].data.time if self.robots else np.nan
        if self.mode == 'compare':
            z, fval, exitflag, info = daqp.solve(H, g, A, b, bl, sense, **kw)
            u_qp = z[iu] if z is not None else np.full(nu, np.nan)
            at_bound = bool(np.any(np.isclose(u_qp, lb, atol=1e-6) | np.isclose(u_qp, ub, atol=1e-6)))
            self.rec.append((t, np.linalg.norm(np.clip(u_cf, lb, ub) - u_qp) / max(np.linalg.norm(u_qp), 1e-12),
                             at_bound, lam, np.linalg.norm(u_static), np.linalg.norm(u_pd),
                             np.linalg.norm(u_clf_task), np.linalg.norm(u_clf_damp)))
            return z, fval, exitflag, info
        self.rec.append((t, 0.0, bool(np.any((u_cf < lb) | (u_cf > ub))), lam, np.linalg.norm(u_static),
                         np.linalg.norm(u_pd), np.linalg.norm(u_clf_task), np.linalg.norm(u_clf_damp)))
        return z_cf, 0.0, 1, {}

    def summary(self):
        r = np.array(self.rec, dtype=float)
        t = r[:, 0] - r[0, 0]
        head = ('|u_cf - u_qp|/|u_qp| median (max)' if self.mode == 'compare'
                else 'closed-form run')
        print(f'closed-form law, mode {self.mode}: {head}')
        for k in range(int(np.ceil(t[-1] / 10.0 - 1e-9))):
            m = (t >= 10 * k) & (t < 10 * k + 10)
            d, bnd, lam, us, upd, uct, ucd = r[m, 1:].T
            diff = f'diff {np.median(d):.1e} ({np.max(d):.1e}) | ' if self.mode == 'compare' else ''
            print(f'  hold {k + 1}: {diff}u at/over a bound {100 * bnd.mean():5.1f}% | lambda med {np.median(lam):8.3g} | '
                  f'|u| parts med: static {np.median(us):.3g}, PD+reg {np.median(upd):.3g}, '
                  f'CLF-task {np.median(uct):.3g}, CLF-damping {np.median(ucd):.3g}')


class EveryN:
    """Run a controller only every n-th simulation step and hold its input in between
    (zero-order hold): control rate = 1 / (n dt)."""

    def __init__(self, ctrl, n):
        self.ctrl, self.n, self.k, self.last = ctrl, n, 0, None

    def __call__(self, robot, target_vel, target_acc, twist, previous_solution=None):
        if self.last is None or self.k % self.n == 0:
            self.last = self.ctrl(robot, target_vel, target_acc, twist, previous_solution)
        else:
            robot.apply_control_input(self.last.control_input)
            self.last = ControllerResult(task_error=np.linalg.norm(twist[:3]),
                                         control_input=self.last.control_input,
                                         lyapunov_value=self.last.lyapunov_value,
                                         previous_solution=self.last.previous_solution, t_ctrl=0.0)
        self.k += 1
        return self.last


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--robot', default='spirob_horz', choices=['helix', 'tendon', 'spirob_horz'])
    ap.add_argument('--experiment', default='sequence', choices=['set', 'sequence', 'tracking'])
    ap.add_argument('--target_pos', default='pos4', choices=['pos1', 'pos2', 'pos3', 'pos4'])
    ap.add_argument('--sim_duration', type=float, default=10.0, help="'set' experiment length [s]")
    ap.add_argument('--omega', default='omg1')
    ap.add_argument('--constraint-forces', action='store_true',
                    help="carry MuJoCo's qfrc_constraint in h (robot.include_constraint_forces)")
    ap.add_argument('--no-constraint-forces', action='store_true',
                    help="leave MuJoCo's qfrc_constraint out of h (include_constraint_forces = False)")
    ap.add_argument('--implicit-mass', action='store_true',
                    help='predict qdd with M + dt*D (what the implicit integrator inverts) instead of M')
    ap.add_argument('--task-cost', action='store_true',
                    help='add the task-acceleration (PD) and reg_qdd terms back to the cost')
    ap.add_argument('--no-overrides', action='store_true', help='ignore OVERRIDES (use robot.py values)')
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                    help='extra robot attribute override, e.g. --set passive_sign=-1 (repeatable)')
    ap.add_argument('--original', action='store_true',
                    help='run the original controllers.IDCLFQPController instead (same overrides), for comparison')
    ap.add_argument('--no-clf', action='store_true', help='drop the CLF row (PD-only full ID)')
    ap.add_argument('--closed-form', choices=['compare', 'run'], default=None,
                    help='original id_clf_qp with its QP replaced by / compared against the closed-form '
                         'KKT law (ClosedFormRelaxedLaw); implies --original')
    ap.add_argument('--no-friction', action='store_true',
                    help='set dof_frictionloss and tendon_frictionloss to 0 in the simulated model')
    ap.add_argument('--control-every', type=int, default=1,
                    help='update the controller every N simulation steps (zero-order hold in between)')
    ap.add_argument('--tag', default='', help='suffix for the results folder/file name, to keep runs apart')
    ap.add_argument('--headless', action='store_true', help='no viewer')
    ap.add_argument('--no-save', action='store_true', help='do not write a CSV')
    args = ap.parse_args()

    os.chdir(ROOT)   # utils / robot use paths relative to the repo root
    overrides = {} if args.no_overrides else dict(OVERRIDES[args.robot])
    if args.constraint_forces:
        overrides['include_constraint_forces'] = True
    if args.no_constraint_forces:
        overrides['include_constraint_forces'] = False
    for item in args.set:
        key, value = item.split('=', 1)
        overrides[key] = float(value)

    robots = []

    class Robot(robot_mod.Robot):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            robots.append(self)
            if args.no_friction:
                self.model.dof_frictionloss[:] = 0.0
                self.model.tendon_frictionloss[:] = 0.0
            for key, value in overrides.items():
                setattr(self, key, value)
            self._setup_clf_matrices()   # Pe depends on e

    # simulate_model builds its controller from IDCLFQPController for control_scheme 'id_clf_qp';
    # hand it this one instead (and the robot subclass with the overrides)
    utils.Robot = Robot
    import controllers.id_clf_qp as id_clf_qp_module
    law = None
    if args.closed_form:
        args.original = True
        law = ClosedFormRelaxedLaw(args.closed_form, robots)
        id_clf_qp_module.daqp = law      # the original controller calls daqp.solve -> law.solve
    if not args.original:
        make = lambda beta=None: IDCLFQPUController(
            beta=beta, implicit_mass=args.implicit_mass, task_cost=args.task_cost,
            use_clf=not args.no_clf)
    else:
        make = id_clf_qp_module.IDCLFQPController
    utils.IDCLFQPController = lambda beta=None: EveryN(make(beta=beta), args.control_every)
    tag = ('id_clf_qp_cf' if args.closed_form == 'run' else
           'id_clf_qp_orig' if args.original else 'id_clf_qp_u')
    if args.tag:
        tag += '_' + args.tag

    start = time.time()
    results = utils.simulate_model(headless=args.headless, control_scheme='id_clf_qp',
                                   target_pos=args.target_pos, experiment=args.experiment,
                                   model_name=args.robot, sim_duration=args.sim_duration,
                                   omega=args.omega)
    results['wall_time'] = time.time() - start
    results['sim_time_total'] = results['sim_time'][-1]
    print(f"final task error {results['task_error'][-1] * 1e3:.2f} mm")
    if law is not None:
        law.summary()
    if not args.no_save:
        path = utils.save_results(results, args.experiment, tag, args.robot,
                                  target_pos=args.target_pos, omega=utils.omega_label(args.omega))
        print(f'Results saved to {path}')


if __name__ == '__main__':
    main()
