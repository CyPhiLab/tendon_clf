"""CLF-QP controller implementation (paper Eq. (11)), solved with DAQP."""

import time

import numpy as np
try:
    import daqp
except ImportError:  # Allow other controllers to load without DAQP installed.
    daqp = None
from .base import BaseController, ControllerResult, pd_acceleration_reference


class CLFQPController(BaseController):
    """
    Control Lyapunov Function Quadratic Programming controller (paper Eq. (11)).

    Input-output linearization of the task position y:
        ÿ = L²f y + Lg Lf y · u,   L²f y = J̇q̇ - J M⁻¹ h,   Lg Lf y = J M⁻¹ B

    Linearized error dynamics η = [e; ė] (e = y - y_ref), η̇ = F η + G μ, with the CLF
        V(η) = ηᵀ Pε η,   V̇(η, μ) = ηᵀ(Fᵀ Pε + Pε F)η + 2 ηᵀ Pε G μ.

    QP over z = [μ; δ]:
        minimize    w1 ‖μ - μ_ref‖² + ρ δ²
        subject to  V̇(η, μ) ≤ -V(η)/ε + δ
                    u = (Lg Lf y)⁺ (-L²f y + μ)
                    u_min ≤ u ≤ u_max
    with μ_ref = ÿ_ref - Kp e - Kd ė. The input map is substituted into the bounds, so they
    become linear inequalities on μ: u_min - b ≤ (Lg Lf y)⁺ μ ≤ u_max - b, b = -(Lg Lf y)⁺ L²f y.
    w1 = robot.reg_task_acc, ρ = robot.reg_dl.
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
        A_u = np.linalg.pinv(LgLfy)          # u = A_u mu + b_u
        b_u = -A_u @ L2fy
        lb, ub = robot.get_control_bounds()
        w1, rho = float(robot.reg_task_acc), float(robot.reg_dl)

        # DAQP solves 1/2 z'Hz + g'z subject to blower <= A z <= bupper.
        H = np.zeros((m + 1, m + 1))
        H[:m, :m] = 2.0 * w1 * np.eye(m)
        H[m, m] = 2.0 * rho
        g = np.zeros(m + 1)
        g[:m] = -2.0 * w1 * mu_des

        A = np.zeros((1 + nu, m + 1))
        bu = np.empty(1 + nu)
        bl = np.empty(1 + nu)
        # CLF row: 2 eta' Pe G mu - delta <= -V/eps - eta'(F'Pe + Pe F) eta
        A[0, :m] = 2.0 * eta @ robot.PeG
        A[0, m] = -1.0
        bu[0] = -V / robot.e - float(eta @ robot.FTPe_PeF @ eta)
        bl[0] = -1e30
        # Input bounds through the input map
        A[1:, :m] = A_u
        bu[1:] = ub - b_u
        bl[1:] = lb - b_u
        sense = np.zeros(1 + nu, dtype=np.intc)

        t_ctrl_start = time.time()
        try:
            z, _, exitflag, _ = daqp.solve(np.ascontiguousarray(H), np.ascontiguousarray(g),
                                           np.ascontiguousarray(A), bu, bl, sense)
        except Exception as exc:
            z, exitflag = None, None
            print(f"DAQP solve failed: {exc}; applying zero input")
        t_ctrl = time.time() - t_ctrl_start

        if z is not None and exitflag >= 1:
            u = np.clip(A_u @ z[:m] + b_u, lb, ub)
            solution = {'u': u.copy(), 'mu': z[:m].copy(), 'dl': np.array([z[m]])}
        else:
            if exitflag is not None:
                print(f"DAQP did not find an optimum (exit flag {exitflag}); applying zero input")
            u = np.zeros(nu)
            solution = previous_solution
        robot.apply_control_input(u)
        return ControllerResult(task_error=np.linalg.norm(twist[:3]), control_input=u.copy(),
                                lyapunov_value=V, previous_solution=solution, t_ctrl=t_ctrl)
