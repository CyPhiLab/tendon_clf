"""Impedance controller implementations."""
import time
import numpy as np
import mujoco
import cvxpy as cp
from .base import BaseController, ControllerResult, pd_acceleration_reference


class ImpedanceController(BaseController):
    """
    Traditional Cartesian impedance controller.
    
    Implements impedance control in task space to achieve compliant interaction
    behavior. The controller renders desired mass, damping, and stiffness properties
    in Cartesian coordinates.
    
    Mathematical Formulation:
    ========================
    
    Task Space Impedance Model:
        Mx*ẍ + Cx*ẋ + Kx*x = F_ext + F_control
    
    where:
        - Mx: Desired task space mass matrix
        - Cx: Desired task space damping matrix  
        - Kx: Desired task space stiffness matrix
        - F_ext: External forces
        - F_control: Control forces
    
    Task Space Dynamics:
        ẍ = J(q)q̈ + J̇(q)q̇
        
    Task Space Mass Matrix:
        Mx = (J(q)M⁻¹(q)Jᵀ(q))⁻¹
        
    where M(q) is the joint space mass matrix.
    
    Control Law:
        f = Λ μd + h(q,q̇)
        h = Λ J M⁻¹(Cq̇ + τp) - Λ J̇q̇
        τ = Jᵀf
        u = clamp(B⁺τ, umin, umax)
        
    where:
        - e = xd - x is the task space error
        - Kp, Kd are proportional and derivative gains
        - ẍd is the desired task space acceleration
        - μd = ẍd + Kp(xd - x) + Kd(ẋd - ẋ)
        - Cq̇ + τp contains Coriolis, gravity, and passive compensation
        - J̄ = M⁻¹JᵀΛ is the dynamically consistent pseudoinverse
    
    The control input is:
        u = B⁺τ
        
    where B⁺ is the Moore-Penrose pseudoinverse of the input matrix B.
    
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
        
    Returns:
    --------
    ControllerResult
        Contains task error and control input
        
    References:
    -----------
    [1] Hogan, N. "Impedance Control: An Approach to Manipulation." 
        Journal of Dynamic Systems, 1985.
    [2] Khatib, O. "A Unified Approach for Motion and Force Control of Robot 
        Manipulators." IEEE Journal of Robotics, 1987.
    """
    
    def __call__(self, robot, target_vel, target_acc, twist, previous_solution=None):
        """Impedance controller using on-demand robot physics interface"""
        t_ctrl_start = time.time()

        mujoco.mj_forward(robot.model, robot.data)
        jac = robot.get_jacobian()
        dJ_dt = robot.get_jacobian_derivative(J_precomputed=jac)
        mujoco.mj_forward(robot.model, robot.data)
        robot.update_input_matrix()

        M_inv = robot.get_mass_matrix_inverse()
        dq = robot.get_joint_velocities()
        task_mass_inv = jac @ M_inv @ jac.T
        condition = np.linalg.cond(task_mass_inv)
        if np.isfinite(condition) and condition < 1e10:
            Mx = np.linalg.solve(task_mass_inv, np.eye(task_mass_inv.shape[0]))
        else:
            Mx = np.linalg.pinv(task_mass_inv, rcond=1e-8)
        mu_des = pd_acceleration_reference(target_acc, twist, target_vel, jac @ dq, robot.Kp, robot.Kd)
        generalized_bias = (robot.get_bias_forces() + robot.get_passive_forces()).flatten()
        tau = robot.get_mass_matrix() @ np.linalg.pinv(jac) @ (mu_des - dJ_dt @ dq) + generalized_bias

        # Jbar = M_inv @ jac.T @ Mx
        # C, g = robot.get_coriolis_and_gravity()
        # ydd = mu_des
        # Cy = Jbar.T @ C @ dq - Mx @ dJ_dt @ dq
        # I = np.eye(robot.model.nv)

        # f = Mx @ ydd + Cy + Jbar.T @ (g + robot.get_passive_forces().flatten())
        # tau = jac.T @ f + (I - jac.T @ Jbar.T) @ (C @ dq + g + robot.get_passive_forces().flatten())

        lower, upper = robot.get_control_bounds()
        u = np.clip(robot.pinv_B @ tau, lower, upper)
        t_ctrl = time.time() - t_ctrl_start
        robot.apply_control_input(u)
        
        return ControllerResult(
            task_error=np.linalg.norm(twist[:3]),
            control_input=u.copy(),
            t_ctrl=t_ctrl
        )

class UOSCController(BaseController):
    
    def __call__(self, robot, target_vel, target_acc, twist, previous_solution=None):
        """Underactuated impedance controller using the UIC torque projection."""
        
        # Update input matrix for dynamic robots
        robot.update_input_matrix()

        # Get physics data on-demand
        M_inv = robot.get_mass_matrix_inverse()
        jac = robot.get_jacobian()
        dJ_dt = robot.get_jacobian_derivative()
        dq = robot.get_joint_velocities()
        
        t_ctrl_start = time.time()
        Mx_inv = jac @ M_inv @ jac.T
        if abs(np.linalg.det(Mx_inv)) >= 1e-2:
            Mx = np.linalg.inv(Mx_inv)
        else:
            Mx = np.linalg.pinv(Mx_inv, rcond=1e-2)
        Jbar = M_inv @ jac.T @ Mx
        C, g = robot.get_coriolis_and_gravity()
        mu_des = pd_acceleration_reference(target_acc, twist, target_vel, jac @ dq, robot.Kp, robot.Kd)
        generalized_bias = (robot.get_bias_forces() + robot.get_passive_forces()).flatten()

        # # UIC: project task torque into the dynamically consistent task subspace, then choose the null torque that removes unactuated torque.
        M = robot.get_mass_matrix()
        I = np.eye(robot.model.nv)
        Ip = robot.B @ robot.pinv_B
        N = I - np.linalg.pinv(jac) @ jac
        tau_IC = M @ np.linalg.pinv(jac) @ (mu_des - dJ_dt @ dq) + generalized_bias
        # # tau_null = np.linalg.pinv((Ip - I)) @ (I - Ip) @ tau_IC
        # tau_null = (M @ N @ np.linalg.pinv((Ip - I) @ M @ N, rcond=1e-3) @ (I - Ip) @ tau_IC)  
        # tau = tau_IC + tau_null

        A = (I - Ip) @ M @ N
        b = -(I - Ip) @ tau_IC

        lam = 1e-10
        z = np.linalg.solve(A.T @ A + lam * I, A.T @ b)

        tau_null = M @ N @ z
        tau = tau_IC + tau_null

        lower, upper = robot.get_control_bounds()
        u = np.clip(robot.pinv_B @ tau, lower, upper)
        t_ctrl = time.time() - t_ctrl_start
        try:
            robot.apply_control_input(u)
        except:
            print(f"failed convergence\n")
            pass
        
        return ControllerResult(
            task_error=np.linalg.norm(twist[:3]),
            control_input=u.copy(),
            t_ctrl=t_ctrl
        )

class ImpedanceQPController(BaseController):
    """
    Impedance controller with quadratic programming for actuator limits.
    
    Extends traditional impedance control by formulating it as a quadratic program
    to handle actuator constraints while maintaining impedance behavior.
    
    Mathematical Formulation:
    ========================
    
    Extends ImpedanceController with constrained optimization:
    
    Optimization Problem:
        minimize: ‖J(q)q̈ + J̇(q)q̇ - μd‖² + λq‖q̈‖² + λu‖u‖²
        subject to: Mq̈ + C(q,q̇) + g(q) + τp = Bu  (inverse dynamics)
                   umin ≤ u ≤ umax                   (actuator limits)
    
    where μd = ẍd + Kp*e + Kd*ė is the desired task acceleration from
    impedance control.
    
    This formulation ensures:
    1. Task space impedance behavior when actuator limits are not active
    2. Graceful degradation when approaching actuator limits
    3. Optimal redistribution of control effort across available actuators
    
    The QP framework allows incorporating additional constraints:
    - Joint position/velocity limits
    - Task space constraints
    - Safety constraints
    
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
        Contains task error, control input, and solution cache
        
    References:
    -----------
    [1] Sentis, L. & Khatib, O. "Synthesis of Whole-Body Behaviors through 
        Hierarchical Control of Behavioral Primitives." IJRR, 2005.
    [2] Kanoun, O. et al. "Kinematic Control of Redundant Manipulators: 
        Generalizing the Task-Priority Framework to Inequality Task." 
        IEEE Transactions on Robotics, 2011.
    """
    
    def __call__(self, robot, target_vel, target_acc, twist, previous_solution=None):
        """Impedance QP controller using Robot class"""
        
        # # Update input matrix for dynamic robots
        robot.update_input_matrix()
        
        # Get physics data on-demand
        M = robot.get_mass_matrix()
        jac = robot.get_jacobian()
        dJ_dt = robot.get_jacobian_derivative()
        dq = robot.get_joint_velocities()
        h = robot.get_bias_forces() + robot.get_passive_forces()
        
        Mbar = robot.TinvT @ M @ robot.Tinv
        hbar = robot.TinvT @ h
        Bbar = robot.TinvT @ robot.B
        
        # Desired task acceleration 
        mu_des = pd_acceleration_reference(
            target_acc, twist, target_vel, jac @ dq, robot.Kp, robot.Kd)

        # Generic optimization formulation (robot-agnostic)
        nu = robot.nu
        nq = robot.model.nq
        u = cp.Variable(shape=(nu, ))
        qdd = cp.Variable(shape=(nq, ))

        r_theta = Mbar @ robot.T @ qdd + hbar - Bbar @ u
        objective = cp.Minimize(robot.reg_task_acc * cp.square(
                                    cp.norm(dJ_dt @ dq + jac @ qdd - mu_des))
                                + robot.reg_qdd * cp.square(cp.norm(qdd))  
                                + robot.reg_u * cp.square(cp.norm(u)) 
                                )

        # Actuated rows only: nu of them when underactuated, all nv when fully actuated.
        constraints = [r_theta[:robot.n_act] == 0]
        constraints += robot.get_control_constraints(u)

        prob = cp.Problem(objective=objective, constraints=constraints)
        
        # Warm start with previous solution if available
        if previous_solution is not None:
            try:
                u.value = previous_solution['u']
                qdd.value = previous_solution['qdd'] 
            except:
                pass  # If warm start fails, proceed without it
        try:
            t_ctrl_start = time.time()
            prob.solve(solver=cp.SCS, verbose=False, warm_start=True)
            t_ctrl = time.time() - t_ctrl_start
            if u.value is not None:
                robot.apply_control_input(u.value)

                current_solution = {
                    'u': u.value.copy(),
                    'qdd': qdd.value.copy()
                }

                return ControllerResult(
                    task_error=np.linalg.norm(twist[:3]),
                    control_input=u.value.copy(),
                    previous_solution=current_solution,
                    t_ctrl=t_ctrl
                )
            else:
                print(f"failed convergence - no solution\n")
                return ControllerResult(
                    task_error=np.linalg.norm(twist[:3]),
                    control_input=np.zeros((nu, 1)),
                    previous_solution=previous_solution,
                    t_ctrl=t_ctrl
                )
        except Exception as e:
            print(f"failed convergence - exception: {e}\n")
            return ControllerResult(
                task_error=np.linalg.norm(twist[:3]),
                control_input=np.zeros((nu, 1)),
                previous_solution=previous_solution,
                t_ctrl=t_ctrl
            )
        
