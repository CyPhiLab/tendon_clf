"""CLF-QP solved over the inputs u (paper Eq. (11)), with DAQP: the baseline for over-actuated, pull-only robots.

Moved from ~/scratch/tendon_clf/tune/clf_qp_u.py (2026-12-23). controllers/clf_qp.py keeps the form over mu with
u = (Lg Lf y)^+ (mu - L2f y), which is infeasible at nearly every step on the MyoHand (39 muscles) and helix9 (9 cables),
so it applies zero input there. This class is that same QP solved over u; robot.clf_qp_pinv = True restores the old form."""

import time

import numpy as np
try:
    import daqp
except ImportError:  # Allow other controllers to load without DAQP installed.
    daqp = None
from .base import BaseController, ControllerResult, pd_acceleration_reference

# Input regularization in the over-u QP, relative to w1 ||LgLfy||^2: small enough that the task term dominates (the
# solution is the minimum-norm input for the requested task acceleration), large enough to keep H positive definite.
CLF_QP_U_REG = 1e-6


class CLFQPUController(BaseController):
    """
    Control Lyapunov Function Quadratic Programming controller (paper Eq. (11)).
    Input-output linearization of the task position y:
        ÿ = L²f y + Lg Lf y · u,   L²f y = J̇q̇ - J M⁻¹ h,   Lg Lf y = J M⁻¹ B
    Linearized error dynamics η = [e; ė] (e = y - y_ref), η̇ = F η + G μ, with the CLF
        V(η) = ηᵀ Pε η,   V̇(η, μ) = ηᵀ(Fᵀ Pε + Pε F)η + 2 ηᵀ Pε G μ.
    QP over z = [u; δ], with μ = L²f y + Lg Lf y · u:
        minimize    w1 ‖μ - μ_ref‖² + λ ‖u‖² + ρ δ²
        subject to  V̇(η, μ) ≤ -V(η)/ε + δ
                    u_min ≤ u ≤ u_max
    with μ_ref = ÿ_ref - Kp e - Kd ė, w1 = robot.reg_task_acc, ρ = robot.reg_dl, and λ tiny (CLF_QP_U_REG relative
    to w1 ‖Lg Lf y‖²): it only picks the minimum-norm u among inputs giving the same μ, so with no bound active this is
    the pseudoinverse controller u = (Lg Lf y)⁺ (μ - L²f y).
    Solving over u (2026-12-14) instead of over μ with u = (Lg Lf y)⁺ (μ - L²f y): when nu > task_dim the old form
    confined u to a task_dim-dimensional slice of the input space, which for pull-only cables (helix9) rarely contains
    an input with every cable pulling, so the QP was infeasible on most steps and applied zero input. Over u, the QP
    can add the common-mode tension that pull-only inputs need. robot.clf_qp_pinv = True restores the old form.
    """

    def __call__(self, robot, target_vel, target_acc, twist, previous_solution=None):
        robot.update_input_matrix()

        jac = robot.get_jacobian()
        dJ_dt = robot.get_jacobian_derivative()
        dq = robot.get_joint_velocities()
        M_inv = robot.get_mass_matrix_inverse()
        h = robot.get_bias_forces() + robot.get_passive_forces()

        m, nu = robot.task_dim, robot.nu
        eta = np.concatenate((-twist, jac @ dq - target_vel), axis=0)
        mu_des = pd_acceleration_reference(
            target_acc, twist, target_vel, jac @ dq, robot.Kp, robot.Kd)
        V = float(eta @ robot.Pe @ eta)

        L2fy = dJ_dt @ dq - jac @ M_inv @ h
        LgLfy = jac @ M_inv @ robot.B
        lb, ub = robot.get_control_bounds()
        w1, rho = float(robot.reg_task_acc), float(robot.reg_dl)
        t_ctrl_start = time.time()
        if getattr(robot, 'clf_qp_pinv', False):
            z, exitflag, u_of = self._solve_mu(robot, eta, mu_des, V, L2fy, LgLfy, lb, ub, w1, rho, m, nu)
        else:
            z, exitflag, u_of = self._solve_u(robot, eta, mu_des, V, L2fy, LgLfy, lb, ub, w1, rho, m, nu)
        t_ctrl = time.time() - t_ctrl_start
        if z is not None and exitflag >= 1:
            u = np.clip(u_of(z), lb, ub)
            solution = {'u': u.copy(), 'mu': (L2fy + LgLfy @ u).copy(), 'dl': np.array([z[-1]])}
        else:
            if exitflag is not None:
                print(f"DAQP did not find an optimum (exit flag {exitflag}); applying zero input")
            u = np.zeros(nu)
            solution = previous_solution
        robot.apply_control_input(u)
        return ControllerResult(task_error=np.linalg.norm(twist[:3]), control_input=u.copy(),
                                lyapunov_value=V, previous_solution=solution, t_ctrl=t_ctrl)

    @staticmethod
    def _daqp(H, g, A, bu, bl):
        try:
            z, _, exitflag, _ = daqp.solve(np.ascontiguousarray(H), np.ascontiguousarray(g), np.ascontiguousarray(A),
                                           np.ascontiguousarray(bu), np.ascontiguousarray(bl),
                                           np.zeros(len(bu), dtype=np.intc))
            return z, exitflag
        except Exception as exc:
            print(f"DAQP solve failed: {exc}; applying zero input")
            return None, None

    def _solve_u(self, robot, eta, mu_des, V, L2fy, LgLfy, lb, ub, w1, rho, m, nu):
        """QP over z = [u; delta] (the default)."""
        lam = CLF_QP_U_REG * w1 * max(np.linalg.norm(LgLfy, 2) ** 2, 1e-12)
        H = np.zeros((nu + 1, nu + 1))
        H[:nu, :nu] = 2.0 * (w1 * LgLfy.T @ LgLfy + lam * np.eye(nu))
        H[nu, nu] = 2.0 * rho
        g = np.zeros(nu + 1)
        g[:nu] = 2.0 * w1 * LgLfy.T @ (L2fy - mu_des)
        # CLF row: 2 eta' Pe G (L2fy + LgLfy u) - delta <= -V/eps - eta'(F'Pe + Pe F) eta;  bounds as box rows
        cg = 2.0 * eta @ robot.PeG
        A = np.zeros((1 + nu, nu + 1))
        A[0, :nu] = cg @ LgLfy
        A[0, nu] = -1.0
        A[1:, :nu] = np.eye(nu)
        bu = np.concatenate(([-V / robot.e - float(eta @ robot.FTPe_PeF @ eta) - float(cg @ L2fy)], ub))
        bl = np.concatenate(([-1e30], lb))
        z, flag = self._daqp(H, g, A, bu, bl)
        return z, flag, (lambda z_: z_[:nu])

    def _solve_mu(self, robot, eta, mu_des, V, L2fy, LgLfy, lb, ub, w1, rho, m, nu):
        """Old form (robot.clf_qp_pinv): QP over z = [mu; delta] with u = (LgLfy)^+ (mu - L2fy)."""
        A_u = np.linalg.pinv(LgLfy)          # u = A_u mu + b_u
        b_u = -A_u @ L2fy
        H = np.zeros((m + 1, m + 1))
        H[:m, :m] = 2.0 * w1 * np.eye(m)
        H[m, m] = 2.0 * rho
        g = np.zeros(m + 1)
        g[:m] = -2.0 * w1 * mu_des
        A = np.zeros((1 + nu, m + 1))
        A[0, :m] = 2.0 * eta @ robot.PeG
        A[0, m] = -1.0
        A[1:, :m] = A_u
        bu = np.concatenate(([-V / robot.e - float(eta @ robot.FTPe_PeF @ eta)], ub - b_u))
        bl = np.concatenate(([-1e30], lb - b_u))
        z, flag = self._daqp(H, g, A, bu, bl)
        return z, flag, (lambda z_: A_u @ z_[:m] + b_u)
