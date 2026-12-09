#!/usr/bin/env python3
"""Standalone ID-CLF-QP for the tendon-driven helix (mujoco_models/helix/helix_body_copy.xml).

This script replicates the repository's ID-CLF-QP pipeline (controllers/id_clf_qp.py driven
through robot.py) without importing either. It changes one thing: the input matrix.

State-dependent input matrix
----------------------------
robot.py models the helix as a constant B, the block-identity map from 9 virtual inputs to the
36 joints. helix_body_copy.xml instead drives the arm with 9 spatial tendons (three cables in
each of three modules, ending at segments 4, 8 and 12) through ``motor`` actuators with
gear g = 31.75. MuJoCo's generalized actuator force is

    qfrc_actuator = R(q)^T u,      R(q) = g * dL/dq   (nu x nv),

where L(q) are the tendon lengths and u = ctrl ∈ [-1.9, 0] (cables only pull). The input
matrix is therefore

    B(q) = R(q)^T = g * (dL/dq)^T   ∈ R^{36 x 9},

which is rebuilt from ``data.actuator_moment`` at every control step. The moment arms change
substantially over the workspace: ||B(q) - B(q_rest)|| / ||B(q_rest)|| ≈ 1.2 at full pull.

The actuated/unactuated split follows B(q) as well: T(q) = [B(q)^T; N(q)], with the rows of
N(q) an orthonormal basis of null(B(q)^T). The actuated rows of T^{-T}(M q̈ + h - B u) are
B^+(q)(M q̈ + h) - u. They do not depend on which basis N(q) the SVD returns, so the
basis's non-uniqueness (sign flips, rotations within null(B^T)) does not affect the relaxed ID.

Pipeline (same as controllers/id_clf_qp.py)
--------------------------------------------
    η = [-e; J q̇ - ẋ_d],   V = ηᵀ P_e η + β ½ q̇ᵀ M q̇,   P_e from the CARE with 1/ε scaling
    μ_d = ẍ_d + K_p e + K_d (ẋ_d - J q̇)
    min_{q̈,u,δ}  w_task ||J q̈ + J̇ q̇ - μ_d||² + λ_q ||q̈||² + λ_u ||u||² + λ_δ δ²  [+ λ_unact ...]
    s.t.  V̇(q̈, u) ≤ -V/ε + δ                                         (CLF)
          [T^{-T}(M q̈ + h - B u)]_{1:n_dyn} = 0                       (relaxed or full ID)
          u_min ≤ u ≤ u_max
solved with DAQP. The model is M(q) q̈ + C(q, q̇) q̇ + D q̇ + K q + G(q) = B(q) u, i.e.
h = qfrc_bias - qfrc_spring - qfrc_damper: no joint-limit, friction-loss or contact forces
(``--constraint-forces`` / ``--contact-forces`` add the measured ones back).

Making it converge on this model
-------------------------------
With the original settings (``--preset pipeline``) the tip does not converge: it pulls the coils
into contact and stays ~12 cm off. Two causes, and the fixes in ``--preset tuned`` (default):
  1. Damping-dominated joints. Their fast time constants (m/c ≈ 4 ms) are about twice the
     control period, so the instantaneous M^-1 f is a poor guide to the motion f produces.
     Planning with the implicit effective mass M + ΔD + Δ²K over Δ = 20 ms (``--horizon``)
     fixes this; the 3-D position task removes angular-velocity rows that fight tracking.
  2. Axial self-contact. Under tension the plates of consecutive modules close the gap across
     the spring between them and touch. ``--cbf`` adds an exponential control barrier function
     on the signed distance of every collidable geom pair (AxialContactBarrier), enforced on
     the acceleration the plant actually produces, so the coils never touch.
With both, the tip converges to < 0.1 mm on set points and tracks the 4 cm circle to ~0.01 mm
with no contact at all. The barrier bounds the workspace: lifting the tip above z ≈ 0.31 needs
the coils pressed together, so such targets stop at the barrier (``--no-cbf`` reaches them
through contact). Soft unactuated penalties (``--reg-unact``), full ID and ``--constraint-aware``
did not help.

Two models (--model)
--------------------
  helix_tendon (default)  helix_body_copy.xml as described above: 9 cables, B(q) = R(q)^T,
                          h = qfrc_bias - qfrc_passive, default preset "tuned".
  helix_old               robot.py's "helix" (helix_horz_control.xml): 36 joint motors driven by
                          9 inputs through robot.py's constant block B (input j of a module
                          drives that joint of all four of its segments), u in [-25, 25] with the
                          compression inputs >= 0, every joint's stiffness and damping set to 0.2,
                          no gravity settle, and robot.py's dynamics constraint
                          h = qfrc_bias + qfrc_passive (passive_sign = +1; MuJoCo's equation of
                          motion gives -1, which --passive-sign -1 selects). Default preset
                          "robotpy": robot.py's helix + id_clf_qp gains, control every 1 ms step.
                          It matches robot.py's run once robot.py's one-step lag is removed
                          (robot.py evaluates M and h at the previous step's state).

Examples:
    python helix_clf.py                                    # set point with viewer, drag the target
    python helix_clf.py --model helix_old                  # robot.py's helix, robot.py settings
    python helix_clf.py --model helix_old --preset tuned --no-cbf   # old helix, tuned gains
    python helix_clf.py --preset pipeline --headless       # original pipeline settings
    python helix_clf.py --no-cbf --headless                # tuned, but allow coil contact
    python helix_clf.py --headless --duration 4
    python helix_clf.py --experiment sequence --headless
    python helix_clf.py --experiment tracking --omega 1.0 --headless
    python helix_clf.py --full-id --headless               # all 36 ID rows as equalities
    python helix_clf.py --constant-B --headless            # freeze B at the rest pose (ablation)
"""

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy import linalg

try:
    import daqp
except ImportError:  # keep --help usable without the solver installed
    daqp = None


XML_PATH = Path(__file__).resolve().parent / "mujoco_models" / "helix" / "helix_body_copy.xml"
# robot.py's "helix": the same arm driven by 36 joint motors (no tendons).
OLD_XML_PATH = Path(__file__).resolve().parent / "mujoco_models" / "helix" / "helix_horz_control.xml"
MODELS = ("helix_tendon", "helix_old")
TASK_SITE = "ee"
# Measured reachable set of the "ee" site (see the file's "meta" entry for the settings it holds for).
REACH_PATH = Path(__file__).resolve().parent / "mujoco_models" / "helix" / "reachable_region.npz"
FULL_ID_SING_TOL = 1e-14  # DAQP singularity tolerance when all nv ID rows are equalities

# Targets (m) inside the contact-free workspace of helix_body_copy.xml. The arm hangs from
# z = 0.70 with the end effector at z ≈ 0.20 at rest; pulling the cables lifts and bends it.
# Lifting the tip above z ≈ 0.31 needs the coils pressed together (axial contact), which the
# barrier (--cbf) forbids; without it the arm reaches z ≈ 0.6 through contact.
SET_TARGET = np.array([0.04, 0.0, 0.28])
SEQUENCE_TARGETS = np.array([
    [0.05, 0.00, 0.28],
    [0.00, 0.05, 0.28],
    [-0.05, 0.00, 0.28],
    [0.00, -0.05, 0.28],
])
SEQUENCE_HOLD_SECONDS = 300.0
CIRCLE_CENTER = np.array([0.0, 0.0, 0.28])
CIRCLE_RADIUS = 0.04

# Command-line presets. "pipeline" reproduces the repository's helix + id_clf_qp settings with
# instantaneous dynamics. "tuned" is what converges on helix_body_copy.xml (with self-contact):
#   * horizon 20 ms: plan with the implicit effective mass M + ΔD + Δ²K. The joints are
#     damping-dominated (fast time constants ≈ 4 ms against a 2 ms control period), so the
#     instantaneous M^-1 f points the tip in a different direction from the motion the force
#     produces a few ms later. This is the change that matters most.
#   * task_dim 3: the angular-velocity rows of the 6-D task oppose the tip rotation a
#     translation needs (tracking RMS 9.2 -> 2.0 mm).
#   * Kp 1000, ε 0.03, reg_qdd 0.5, reg_u 0.1: faster, less regularized, otherwise unchanged.
#   * cbf: the axial-contact barrier keeps the coils apart (no self-contact at all).
#   "robotpy" is robot.py's helix + id_clf_qp exactly (ε = 0.04, control every 1 ms step); it
#   is the default for --model helix_old.
PRESETS = {
    "pipeline": dict(task_dim=6, kp=300.0, epsilon=0.1, reg_qdd=2.0, reg_u=1.5, horizon=0.0,
                     cbf=False, control_rate=500.0),
    "tuned": dict(task_dim=3, kp=1000.0, epsilon=0.03, reg_qdd=0.5, reg_u=0.01, horizon=0.02,
                  cbf=True, control_rate=500.0),
    "robotpy": dict(task_dim=6, kp=300.0, epsilon=0.04, reg_qdd=2.0, reg_u=1.5, horizon=0.0,
                    cbf=False, control_rate=1000.0),
}
DEFAULT_PRESET = {"helix_tendon": "tuned", "helix_old": "robotpy"}
DEFAULT_SETTLE = {"helix_tendon": 2.0, "helix_old": 0.0}   # robot.py starts the old helix straight


@dataclass
class Gains:
    """Controller parameters. Defaults follow robot.py's helix + id_clf_qp settings."""
    task_dim: int = 6          # 6: position + zero-angular-velocity rows, as in robot.py
    Kp: float = 2000.0
    Kd: float = 2.0 * np.sqrt(2000.0)
    epsilon: float = 0.05       # CLF rate parameter, γ = 1/ε (spirob_clf.py's helix value)
    beta: float = 50.0          # kinetic-energy weight in V
    reg_task_acc: float = 5.5
    reg_qdd: float = 2.0
    reg_u: float = 1.5
    reg_dl: float = 1000.0
    reg_unact: float = 0.0     # soft penalty on the dropped (unactuated) rows; 0 = relaxed ID
    unact_form: str = "accel"  # "accel": ||q̈ - M^-1(Bu - h)||², "rows": ||Mbar_u T q̈ + hbar_u||²
    full_id: bool = False
    include_constraint_forces: bool = False  # joint-limit + friction-loss forces in h
    include_contact_forces: bool = False     # with the above, also the contact forces
    constraint_aware: bool = False  # linearize the constraint-force response to u into B
    horizon: float = 0.0       # Δ > 0: plan with M + Δ D + Δ² K (average q̈ over Δ, implicit)
    cbf: bool = False          # axial-contact barrier (AxialContactBarrier)
    cbf_on: str = "physical"   # "physical": b̈ from M^-1(Bu - h) (in u); "plan": from planned q̈
    cbf_margin: float = -0.001
    cbf_activation: float = 0.015
    cbf_alpha: float = 20.0
    reg_cbf: float = 1e4


# ----------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------

def load_model(xml_path, timestep=None):
    """Compile the helix with a draggable mocap target and a side camera added on top.

    The XML file itself is left untouched; the additions live only in the compiled model.
    """
    spec = mujoco.MjSpec.from_file(str(xml_path))
    if spec.body("target") is None:   # helix_horz_control.xml already has one
        target = spec.worldbody.add_body(name="target", mocap=True, pos=SET_TARGET.tolist())
        target.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.01, 0.0, 0.0],
                        contype=0, conaffinity=0, rgba=[1.0, 0.2, 0.2, 0.8])
    spec.worldbody.add_camera(name="side", pos=[0.0, -1.3, 0.45],
                              xyaxes=[1, 0, 0, 0, 0, 1])
    model = spec.compile()
    if timestep is not None:
        model.opt.timestep = timestep
    return model


@dataclass
class Plant:
    """What differs between the helix models: how the inputs u reach the actuators, their
    bounds, and the sign of the passive force in the dynamics constraint.

        ctrl = B_applied u,     B(q) = R(q)^T B_applied,
        h = qfrc_bias + passive_sign * (qfrc_spring + qfrc_damper).

    MuJoCo's equation of motion, M q̈ + qfrc_bias = qfrc_passive + qfrc_actuator + ...,
    gives passive_sign = -1. robot.py's old helix uses +1 (its ``passive_sign``), which the
    helix_old model reproduces by default (--passive-sign overrides it).
    """
    name: str
    B_applied: np.ndarray   # (model.nu, n_inputs)
    lb: np.ndarray          # bounds on u
    ub: np.ndarray
    ctrl_lb: np.ndarray     # actuator-level lower bounds (step direction in constraint_sensitivity)
    passive_sign: float
    input_names: list

    @property
    def n_inputs(self):
        return self.B_applied.shape[1]

    @property
    def direct(self):
        """True when the inputs are the actuator controls themselves (B_applied = I)."""
        return (self.B_applied.shape[0] == self.B_applied.shape[1]
                and np.array_equal(self.B_applied, np.eye(self.B_applied.shape[0])))


def build_model(name, xml_path=None, timestep=None):
    """Compiled model for --model name, with robot.py's settings for helix_old."""
    model = load_model(xml_path or (XML_PATH if name == "helix_tendon" else OLD_XML_PATH),
                       timestep)
    if name == "helix_old":
        model.opt.gravity[:] = (0.0, 0.0, -9.81)
        # robot.py (override_passives): every joint gets stiffness 0.2 and damping 0.2.
        model.jnt_stiffness[:] = 0.2
        model.dof_damping[:] = 0.2
    return model


def make_plant(name, model, passive_sign=None):
    """Actuation, input bounds and passive sign of the tendon helix or robot.py's old helix."""
    if name == "helix_tendon":
        # 9 cables: u = ctrl in [-1.9, 0] (pull only), B(q) = R(q)^T from the tendon moment arms.
        lb, ub = model.actuator_ctrlrange[:, 0].copy(), model.actuator_ctrlrange[:, 1].copy()
        return Plant(name, np.eye(model.nu), lb, ub, lb.copy(),
                     -1.0 if passive_sign is None else float(passive_sign),
                     [model.actuator(i).name for i in range(model.nu)])
    if name == "helix_old":
        # robot.py's helix: 36 joint motors (gear 1); input j of module i drives the matching
        # joint (yaw, lat, comp) of all four segments of that module, a constant block map.
        if model.nu != 36:
            raise ValueError(f"helix_old expects 36 joint motors, the model has {model.nu}")
        B_blk = np.zeros((36, 9))
        for i in range(3):
            for j in range(4):
                B_blk[i * 12 + j * 3:i * 12 + j * 3 + 3, i * 3:i * 3 + 3] = np.eye(3)
        sel = np.ones(9)
        sel[[2, 5, 8]] = 0.0          # compression inputs only push (lower bound 0)
        return Plant(name, B_blk, -25.0 * sel, np.full(9, 25.0), np.full(model.nu, -np.inf),
                     1.0 if passive_sign is None else float(passive_sign),
                     [f"m{i + 1}_{a}" for i in range(3) for a in ("yaw", "lat", "comp")])
    raise ValueError(f"unknown model {name!r}; choose from {MODELS}")


def input_matrix(model, data):
    """B(q) = R(q)^T (nv x nu) from MuJoCo's sparse actuator moment matrix.

    Requires the position stage (mj_fwdPosition / mj_forward) to be current.
    """
    R = np.zeros((model.nu, model.nv))
    mujoco.mju_sparse2dense(R, data.actuator_moment, data.moment_rownnz,
                            data.moment_rowadr, data.moment_colind)
    return R.T


def complete_basis(B, tol=1e-10):
    """T = [B^T; N] with the rows of N an orthonormal basis of null(B^T) (as robot.py)."""
    Bt = np.asarray(B).T
    _, s, Vt = np.linalg.svd(Bt, full_matrices=True)
    r = int(np.sum(s > tol * (s[0] if s.size else 1.0)))
    if r < Bt.shape[0]:
        raise np.linalg.LinAlgError(f"B(q) lost rank: rank {r} < nu = {Bt.shape[0]}")
    N = Vt[r:, :]
    return np.vstack((Bt, N)), N


def clf_matrices(task_dim, epsilon):
    """P_e, P_e G and FᵀP_e + P_e F for the double-integrator task CLF (robot.py)."""
    m = task_dim
    F = np.zeros((2 * m, 2 * m))
    F[:m, m:] = np.eye(m)
    G = np.zeros((2 * m, m))
    G[m:, :] = np.eye(m)
    P = linalg.solve_continuous_are(F, G, np.eye(2 * m), np.eye(m))
    S = linalg.block_diag(np.eye(m) / epsilon, np.eye(m))
    Pe = S.T @ P @ S
    return Pe, Pe @ G, F.T @ Pe + Pe @ F


def model_damping(model):
    """Joint damping per DOF (dof_damping), the D in the implicit effective mass."""
    return model.dof_damping.copy()


CONTACT_CONSTRAINTS = (mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS,
                       mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL,
                       mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)


def constraint_force(model, data, include_contact=False):
    """Generalized constraint force J_efcᵀ f_efc, optionally without the contact rows.

    qfrc_constraint sums every constraint MuJoCo solved: contacts, joint limits and joint
    friction loss. With include_contact=False only the contact rows are dropped, so the joint
    limits (the compression slides rest on theirs) and friction stay in the model.
    """
    if include_contact:
        return data.qfrc_constraint.copy()
    force = data.efc_force.copy()
    force[np.isin(data.efc_type, CONTACT_CONSTRAINTS)] = 0.0
    out = np.zeros(model.nv)
    mujoco.mj_mulJacTVec(model, data, out, force)
    return out


def constraint_sensitivity(model, data, lb, step=0.02, include_contact=False):
    """S = ∂(constraint force)/∂u at the current state and input (nv x nu), one-sided differences.

    Only the actuation, acceleration and constraint stages are recomputed (q, q̇ are fixed),
    and each step goes into the interior of the input box. Leaves data as it found it.
    """
    u0 = data.ctrl.copy()
    f0 = constraint_force(model, data, include_contact)
    S = np.zeros((model.nv, model.nu))
    for i in range(model.nu):
        s = -step if u0[i] - step >= lb[i] else step
        data.ctrl[i] = u0[i] + s
        mujoco.mj_forwardSkip(model, data, mujoco.mjtStage.mjSTAGE_VEL, 1)
        S[:, i] = (constraint_force(model, data, include_contact) - f0) / s
        data.ctrl[i] = u0[i]
    mujoco.mj_forwardSkip(model, data, mujoco.mjtStage.mjSTAGE_VEL, 1)
    return S


def task_jacobians(model, data, site_id, task_dim):
    """Site Jacobian J and its time derivative J̇ (analytic, mj_jacDot), first task_dim rows."""
    nv = model.nv
    J = np.zeros((6, nv))
    dJ = np.zeros((6, nv))
    mujoco.mj_jacSite(model, data, J[:3], J[3:], site_id)
    mujoco.mj_jacDot(model, data, dJ[:3], dJ[3:], data.site_xpos[site_id],
                     model.site_bodyid[site_id])
    return J[:task_dim], dJ[:task_dim]


# ----------------------------------------------------------------------------------------
# Contact barrier
# ----------------------------------------------------------------------------------------

class AxialContactBarrier:
    """Exponential CBF rows that keep the coils of the helix from touching.

    Under cable tension the plates of consecutive modules close the gap across the spring
    between them and touch (plate-plate and base-plate contacts along the axis). For every pair
    of collision geoms MuJoCo may let collide, the barrier is the signed gap

        b(q) = dist(q) - margin,     ḃ = nᵀ (J_2 - J_1) q̇ = a(q)ᵀ q̇,

    where dist and the witness points p_1, p_2 come from mj_geomDistance, n is the unit
    separating direction and J_i are the point Jacobians at p_i. b has relative degree two, so
    the constraint is the exponential CBF

        b̈ + (α1 + α2) ḃ + α1 α2 b ≥ -σ,     b̈ ≈ aᵀ q̈ + ȧᵀ q̇  (ṅ neglected),

    with a slack σ ≥ 0 penalized in the cost so the QP stays feasible against the input bounds.
    Only pairs closer than `activation` contribute rows.
    """

    def __init__(self, model, margin=-0.001, activation=0.015, alphas=(20.0, 20.0)):
        self.margin, self.activation = margin, activation
        self.k1, self.k0 = alphas[0] + alphas[1], alphas[0] * alphas[1]
        filter_parent = not (model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
        geoms = [i for i in range(model.ngeom)
                 if model.geom_contype[i] or model.geom_conaffinity[i]]
        self.pairs = []
        for ia, g1 in enumerate(geoms):
            for g2 in geoms[ia + 1:]:
                b1, b2 = model.geom_bodyid[g1], model.geom_bodyid[g2]
                if b1 == b2:
                    continue
                if not ((model.geom_contype[g1] & model.geom_conaffinity[g2])
                        or (model.geom_contype[g2] & model.geom_conaffinity[g1])):
                    continue
                # MuJoCo skips parent-child pairs unless the parent is the world body.
                w1, w2 = model.body_weldid[b1], model.body_weldid[b2]
                if filter_parent and w1 and w2 and (
                        model.body_weldid[model.body_parentid[w1]] == w2
                        or model.body_weldid[model.body_parentid[w2]] == w1):
                    continue
                self.pairs.append((g1, g2))

    def rows(self, model, data):
        """(b, a, c, ḃ) for every active pair: b̈ ≈ a·q̈ + c, ḃ = a·q̇."""
        out = []
        fromto = np.zeros(6)
        jp1, jp2 = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        jd1, jd2 = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        dq = data.qvel
        for g1, g2 in self.pairs:
            reach = (np.linalg.norm(data.geom_xpos[g1] - data.geom_xpos[g2])
                     - model.geom_rbound[g1] - model.geom_rbound[g2])
            if reach > self.activation:
                continue
            dist = mujoco.mj_geomDistance(model, data, g1, g2, self.activation, fromto)
            if dist >= self.activation:
                continue
            p1, p2 = fromto[:3].copy(), fromto[3:].copy()
            gap = p2 - p1
            norm = np.linalg.norm(gap)
            if norm < 1e-9:
                continue
            n = np.sign(dist if dist != 0 else 1.0) * gap / norm
            b1, b2 = model.geom_bodyid[g1], model.geom_bodyid[g2]
            mujoco.mj_jac(model, data, jp1, None, p1, b1)
            mujoco.mj_jac(model, data, jp2, None, p2, b2)
            mujoco.mj_jacDot(model, data, jd1, None, p1, b1)
            mujoco.mj_jacDot(model, data, jd2, None, p2, b2)
            a = n @ (jp2 - jp1)
            c = float(n @ (jd2 - jd1) @ dq)
            out.append((dist - self.margin, a, c, float(a @ dq), (g1, g2)))
        return out


# ----------------------------------------------------------------------------------------
# Controller
# ----------------------------------------------------------------------------------------

class HelixIDCLFQP:
    """ID-CLF-QP with the state-dependent tendon input matrix B(q)."""

    def __init__(self, model, data, gains, constant_B=None, plant=None):
        if daqp is None:
            raise RuntimeError("DAQP is required: pip install daqp")
        self.model, self.data, self.k = model, data, gains
        self.site_id = model.site(TASK_SITE).id
        self.Pe, self.PeG, self.FTPe_PeF = clf_matrices(gains.task_dim, gains.epsilon)
        self.plant = plant if plant is not None else make_plant("helix_tendon", model)
        self.lb, self.ub = self.plant.lb, self.plant.ub
        self.constant_B = constant_B  # ablation: freeze B (and T) at a fixed configuration
        self.prev = None
        self.barrier = (AxialContactBarrier(model, gains.cbf_margin, gains.cbf_activation,
                                            (gains.cbf_alpha, gains.cbf_alpha))
                        if gains.cbf else None)
        if model.nq != model.nv:
            raise ValueError("ID-CLF-QP requires nq == nv")

    def __call__(self, target_pos, target_vel, target_acc):
        m, d, k = self.model, self.data, self.k
        nv, nu = m.nv, self.plant.n_inputs
        t0 = time.perf_counter()

        # Refresh every derived quantity at the current (q, q̇) with the last applied input,
        # so B(q), h and the constraint forces belong to the state being controlled.
        mujoco.mj_forward(m, d)

        B_applied = self.plant.B_applied
        if self.constant_B is not None:
            B_tendon = self.constant_B
        elif self.plant.direct:
            B_tendon = input_matrix(m, d)          # ctrl = u (the tendon helix)
        else:
            B_tendon = input_matrix(m, d) @ B_applied
        B = B_tendon
        # Model: M(q) q̈ + C(q, q̇) q̇ + D q̇ + K q + G(q) = B(q) u.
        #   qfrc_bias = C q̇ + G (RNE with gravity), qfrc_damper = -D q̇, qfrc_spring = -K q,
        # so h = qfrc_bias - qfrc_spring - qfrc_damper (passive_sign = -1). helix_old keeps
        # robot.py's passive_sign = +1 unless --passive-sign says otherwise.
        # No constraint forces (joint limits, friction loss, contact) unless asked for; the
        # CBF's acceleration prediction uses the same h.
        if self.plant.passive_sign < 0:
            h = d.qfrc_bias - d.qfrc_spring - d.qfrc_damper
        else:
            h = d.qfrc_bias + d.qfrc_spring + d.qfrc_damper
        if k.include_constraint_forces:
            h = h - constraint_force(m, d, k.include_contact_forces)
        if k.constraint_aware:
            # Constraint forces (self-contact between coils, joint limits, friction loss)
            # react to the cable tensions: f_c(u) ≈ f_c(u0) + S (u - u0). Folding S into the
            # input matrix gives the actuation the plant really has, B_eff = B + S, with
            # h_eff = h + S u0 so that M q̈ + h_eff = B_eff u to first order.
            S = constraint_sensitivity(m, d, self.plant.ctrl_lb,
                                       include_contact=k.include_contact_forces)
            B = B_tendon + (S if self.plant.direct else S @ B_applied)
            h = h + S @ d.ctrl
        T, N = complete_basis(B)
        Tinv = np.linalg.inv(T)
        TinvT = Tinv.T

        M = np.zeros((nv, nv))
        mujoco.mj_fullM(m, d, M)
        M_true = M
        if k.horizon > 0.0:
            # The joints are damping-dominated (fast time constants m/c of a few ms), so a force
            # produces the acceleration M^-1 f only for an instant; over a horizon Δ the damping
            # and stiffness forces respond to the motion. Linearizing them at the end of the
            # horizon (as MuJoCo's implicit integrator does over dt) gives
            #   (M + Δ D + Δ² K) q̈_avg + h = B u,
            # so the planned q̈ is the average acceleration the plant delivers over Δ.
            dD = model_damping(m)
            K = m.jnt_stiffness[m.dof_jntid]
            M = M + np.diag(k.horizon * dD + k.horizon**2 * K)
        J, dJ = task_jacobians(m, d, self.site_id, k.task_dim)
        dq = d.qvel.copy()

        # Task error: position only; the angular rows (task_dim = 6) see zero error and
        # therefore only regulate the end-effector angular velocity, as in robot.py.
        twist = np.zeros(k.task_dim)
        twist[:3] = target_pos - d.site_xpos[self.site_id]
        xd_vel = np.zeros(k.task_dim)
        xd_acc = np.zeros(k.task_dim)
        xd_vel[:3], xd_acc[:3] = target_vel, target_acc

        eta = np.concatenate((-twist, J @ dq - xd_vel))
        mu_des = xd_acc + k.Kp * twist + k.Kd * (xd_vel - J @ dq)
        task_V = float(eta @ self.Pe @ eta)
        kinetic = 0.5 * float(dq @ M_true @ dq)
        V = task_V + k.beta * kinetic

        eta_PeG = eta @ self.PeG
        clf_qdd = 2.0 * eta_PeG @ J
        clf_const = float(eta @ self.FTPe_PeF @ eta + 2.0 * eta_PeG @ (dJ @ dq - xd_acc))
        clf_u = np.zeros(nu)
        if k.beta > 0.0:
            # d/dt ½ q̇ᵀMq̇ = q̇ᵀ(B u + passive + constraint - ∇U_gravity)
            qvel = d.qvel.copy()
            passive, constraint = d.qfrc_passive.copy(), d.qfrc_constraint.copy()
            d.qvel[:] = 0.0
            mujoco.mj_forward(m, d)
            grav = d.qfrc_bias.copy()
            d.qvel[:] = qvel
            mujoco.mj_forward(m, d)
            clf_u = k.beta * (dq @ B)
            clf_const += k.beta * float(dq @ (passive + constraint - grav))
        clf_rhs = -V / k.epsilon - clf_const

        # Transformed inverse dynamics: Mbar T q̈ + hbar = Bbar u with Bbar = [I; 0].
        Mbar_T = TinvT @ M          # = (T^-T M T^-1) T
        hbar = TinvT @ h
        Bbar = TinvT @ B
        n_dyn = nv if k.full_id else nu

        bars = self.barrier.rows(m, d) if self.barrier is not None else []
        nb = len(bars)
        i_qdd, i_u, i_dl = slice(0, nv), slice(nv, nv + nu), nv + nu
        i_sl = slice(nv + nu + 1, nv + nu + 1 + nb)
        nvar = nv + nu + 1 + nb
        H = np.zeros((nvar, nvar))
        g = np.zeros(nvar)
        H[i_qdd, i_qdd] = 2.0 * k.reg_qdd * np.eye(nv) + 2.0 * k.reg_task_acc * (J.T @ J)
        g[i_qdd] = 2.0 * k.reg_task_acc * (J.T @ (dJ @ dq - mu_des))
        H[i_u, i_u] = 2.0 * k.reg_u * np.eye(nu)
        H[i_dl, i_dl] = 2.0 * k.reg_dl
        H[i_sl, i_sl] = 2.0 * k.reg_cbf * np.eye(nb)
        if k.reg_unact > 0.0 and not k.full_id:
            if k.unact_form == "rows":
                Mu_T, hu = Mbar_T[nu:], hbar[nu:]
                H[i_qdd, i_qdd] += 2.0 * k.reg_unact * (Mu_T.T @ Mu_T)
                g[i_qdd] += 2.0 * k.reg_unact * (Mu_T.T @ hu)
            else:
                i_qu = slice(0, nv + nu)
                R_un = np.hstack((np.eye(nv), -np.linalg.solve(M, B)))
                r_un = np.linalg.solve(M, h)
                H[i_qu, i_qu] += 2.0 * k.reg_unact * (R_un.T @ R_un)
                g[i_qu] += 2.0 * k.reg_unact * (R_un.T @ r_un)

        rows = 1 + n_dyn + 2 * nu + 2 * nb
        A = np.zeros((rows, nvar))
        b = np.empty(rows)
        dyn = slice(1, 1 + n_dyn)
        up = slice(1 + n_dyn, 1 + n_dyn + nu)
        lo = slice(1 + n_dyn + nu, 1 + n_dyn + 2 * nu)
        r0 = 1 + n_dyn + 2 * nu
        if nb:
            # b̈ + k1 ḃ + k0 b ≥ -σ, written as -b̈ - σ ≤ k1 ḃ + k0 b. With cbf_on="physical",
            # b̈ uses the acceleration the plant produces, q̈ = M^-1 (B u - h) (M includes the
            # horizon terms), so the barrier holds for the real robot and not only for the
            # relaxed plan, whose q̈ the unactuated rows do not constrain.
            Bars = np.array([bar[1] for bar in bars])
            if k.cbf_on == "physical":
                MinvB = np.linalg.solve(M, B)
                Minvh = np.linalg.solve(M, h)
                A[r0:r0 + nb, i_u] = -Bars @ MinvB
                extra = -Bars @ Minvh
            else:
                A[r0:r0 + nb, i_qdd] = -Bars
                extra = np.zeros(nb)
            A[r0:r0 + nb, i_sl] = -np.eye(nb)
            b[r0:r0 + nb] = np.array([bar[2] + self.barrier.k1 * bar[3]
                                      + self.barrier.k0 * bar[0] for bar in bars]) + extra
            A[r0 + nb:, i_sl] = -np.eye(nb)   # σ ≥ 0
            b[r0 + nb:] = 0.0
        A[0, i_qdd], A[0, i_u], A[0, i_dl], b[0] = clf_qdd, clf_u, -1.0, clf_rhs
        A[dyn, i_qdd] = Mbar_T[:n_dyn]
        A[dyn, i_u] = -Bbar[:n_dyn]
        b[dyn] = -hbar[:n_dyn]
        A[up, i_u], b[up] = np.eye(nu), self.ub
        A[lo, i_u], b[lo] = -np.eye(nu), -self.lb
        blower = np.full(rows, -1e30)
        blower[dyn] = b[dyn]
        sense = np.zeros(rows, dtype=np.intc)
        sense[dyn] = 5  # equality
        opts = {"sing_tol": FULL_ID_SING_TOL} if n_dyn == nv else {}
        if self.prev is not None and self.prev.size == nvar:
            opts["primal_start"] = self.prev

        z, _, exitflag, _ = daqp.solve(np.ascontiguousarray(H), g, np.ascontiguousarray(A),
                                       b, blower, sense, **opts)
        t_ctrl = time.perf_counter() - t0
        ok = exitflag >= 1 and z is not None
        if not ok:
            print(f"t={d.time:.3f}s: DAQP exit flag {exitflag}; applying zero input")
            u, qdd, dl = np.zeros(nu), np.full(nv, np.nan), np.nan
            self.prev = None
        else:
            qdd, u, dl = z[i_qdd], np.clip(z[i_u], self.lb, self.ub), float(z[i_dl])
            self.prev = z.copy()
        d.ctrl[:] = u if self.plant.direct else B_applied @ u

        # Diagnostics: how far the planned motion is from what the plant will actually do.
        # r = M q̈ + h - B u is the virtual force the relaxed ID leaves unbalanced; it lies in
        # span(N^T) and vanishes under full ID.
        sv = np.linalg.svd(B, compute_uv=False)
        diag = {"V": V, "task_V": task_V, "kinetic": kinetic, "delta": dl,
                "sigma_min_B": float(sv[-1]), "cond_B": float(sv[0] / sv[-1]),
                "t_ctrl": t_ctrl, "ok": ok, "cbf_active": nb,
                "cbf_min": float(min(bar[0] for bar in bars)) if nb else np.nan,
                "cbf_slack": float(z[i_sl].max()) if ok and nb else 0.0}
        if ok:
            r = M @ qdd + h - B @ u
            qdd_phys = np.linalg.solve(M, B @ u - h)
            diag["unact_force"] = float(np.linalg.norm(r))
            diag["qdd_gap"] = float(np.linalg.norm(qdd - qdd_phys))
            diag["Vdot_cert"] = float(clf_qdd @ qdd + clf_u @ u + clf_const)
            diag["Vdot_phys_est"] = float(clf_qdd @ qdd_phys + clf_u @ u + clf_const)
        return u, diag


# ----------------------------------------------------------------------------------------
# Experiment
# ----------------------------------------------------------------------------------------

def reference(t, args):
    """Target position, velocity and acceleration at time t."""
    zero = np.zeros(3)
    if args.experiment == "sequence":
        i = min(int(t / SEQUENCE_HOLD_SECONDS), len(SEQUENCE_TARGETS) - 1)
        return SEQUENCE_TARGETS[i].copy(), zero, zero
    if args.experiment == "tracking":
        w, r, ph = args.omega, CIRCLE_RADIUS, args.omega * t
        pos = CIRCLE_CENTER + r * np.array([np.cos(ph), np.sin(ph), 0.0])
        vel = r * w * np.array([-np.sin(ph), np.cos(ph), 0.0])
        acc = -r * w**2 * np.array([np.cos(ph), np.sin(ph), 0.0])
        return pos, vel, acc
    return np.asarray(args.target if args.target is not None else SET_TARGET, float), zero, zero


def check_input_matrix(model, data, rng, plant=None):
    """Sanity check: B(q) u must reproduce MuJoCo's qfrc_actuator for a random input."""
    plant = plant if plant is not None else make_plant("helix_tendon", model)
    u = rng.uniform(plant.lb, plant.ub)
    saved = data.ctrl.copy()
    data.ctrl[:] = plant.B_applied @ u
    mujoco.mj_forward(model, data)
    err = np.linalg.norm(input_matrix(model, data) @ plant.B_applied @ u - data.qfrc_actuator)
    data.ctrl[:] = saved
    mujoco.mj_forward(model, data)
    scale = max(np.linalg.norm(data.qfrc_actuator), 1.0)
    if err > 1e-8 * scale:
        raise RuntimeError(f"B(q) u disagrees with qfrc_actuator by {err:.3e}")
    return err


def settle(model, data, seconds):
    """Let the arm hang under gravity with slack cables, then restart the clock."""
    data.ctrl[:] = 0.0
    for _ in range(int(round(seconds / model.opt.timestep))):
        mujoco.mj_step(model, data)
    data.qvel[:] = 0.0
    data.time = 0.0
    mujoco.mj_forward(model, data)


def add_reach_region(scene, path=REACH_PATH, n_theta=48, n_profile=64):
    """Draw the measured reachable region into an mjvScene (visual only, no physics).

    The stored (r, z) outline is revolved about the helix axis into a translucent
    shell.  Returns the number of geoms added
    (stops if the scene is full).
    """
    reach = np.load(path)
    prof = reach["profile"]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
    prof = np.c_[np.interp(np.linspace(0, s[-1], n_profile), s, prof[:, 0]),
                 np.interp(np.linspace(0, s[-1], n_profile), s, prof[:, 1])]
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta + 1)
    ring = lambda a: np.c_[prof[:, 0] * np.cos(a), prof[:, 0] * np.sin(a), prof[:, 1]]
    shell = np.array([0.52, 0.73, 0.95, 0.16], dtype=np.float32)
    start = scene.ngeom

    def new_geom():
        if scene.ngeom >= scene.maxgeom:
            return None
        scene.ngeom += 1
        return scene.geoms[scene.ngeom - 1]

    def triangle(p0, p1, p2):
        e1, e2 = p1 - p0, p2 - p0
        n = np.cross(e1, e2)
        if np.linalg.norm(n) < 1e-12 or (g := new_geom()) is None:
            return
        # The triangle spans the first two columns of the (affine) frame.
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_TRIANGLE, np.ones(3), p0,
                            np.c_[e1, e2, n / np.linalg.norm(n)].ravel(), shell)

    for a0, a1 in zip(theta[:-1], theta[1:]):
        r0, r1 = ring(a0), ring(a1)
        for i in range(n_profile - 1):
            triangle(r0[i], r1[i], r1[i + 1])
            triangle(r0[i], r1[i + 1], r0[i + 1])
    return scene.ngeom - start


def run(args):
    model = build_model(args.model, args.xml, args.timestep)
    if args.comp_scale != 1.0:
        slide = model.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE
        model.jnt_stiffness[slide] *= args.comp_scale
        model.dof_damping[slide[model.dof_jntid]] *= args.comp_scale
    data = mujoco.MjData(model)
    gains = Gains(task_dim=args.task_dim, Kp=args.kp, Kd=2.0 * np.sqrt(args.kp),
                  epsilon=args.epsilon, beta=args.beta, reg_qdd=args.reg_qdd,
                  reg_u=args.reg_u, reg_unact=args.reg_unact,
                  unact_form=args.unact_form, full_id=args.full_id,
                  include_constraint_forces=args.constraint_forces or args.contact_forces,
                  include_contact_forces=args.contact_forces,
                  constraint_aware=args.constraint_aware, horizon=args.horizon,
                  cbf=args.cbf, cbf_on=args.cbf_on, cbf_margin=args.cbf_margin,
                  cbf_activation=args.cbf_activation, cbf_alpha=args.cbf_alpha,
                  reg_cbf=args.reg_cbf)
    plant = make_plant(args.model, model, args.passive_sign)
    print(f"model {args.model} ({plant.n_inputs} inputs, h = qfrc_bias "
          f"{'+' if plant.passive_sign > 0 else '-'} qfrc_passive); "
          f"preset {args.preset}: task_dim={gains.task_dim} Kp={gains.Kp:g} ε={gains.epsilon:g} "
          f"reg_qdd={gains.reg_qdd:g} reg_u={gains.reg_u:g} horizon={gains.horizon * 1e3:g} ms "
          f"{'full' if gains.full_id else 'relaxed'} ID"
          f"{', constraint-aware B' if gains.constraint_aware else ''}"
          f"{', axial-contact CBF' if gains.cbf else ''}")
    settle(model, data, args.settle)
    err = check_input_matrix(model, data, np.random.default_rng(0), plant)
    B_rest = input_matrix(model, data) @ plant.B_applied
    print(f"nv={model.nv}, nu={model.nu}, dt={model.opt.timestep:g}s; "
          f"B(q) check |Bu - qfrc_actuator| = {err:.2e}; "
          f"rest ee = {np.array2string(data.site(TASK_SITE).xpos, precision=3)}")
    controller = HelixIDCLFQP(model, data, gains,
                              constant_B=B_rest.copy() if args.constant_B else None,
                              plant=plant)

    mocap = model.body("target").mocapid[0]
    site_id = model.site(TASK_SITE).id
    dt = model.opt.timestep
    period = 1.0 / args.control_rate
    duration = (len(SEQUENCE_TARGETS) * SEQUENCE_HOLD_SECONDS
                if args.experiment == "sequence" and args.duration is None
                else (args.duration or 6.0))

    viewer = None
    if not args.headless:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(model, data)
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = model.camera("side").id
            if args.show_reach and args.model != "helix_tendon":
                print("--show-reach: the stored region is for helix_tendon only; not drawn")
            elif args.show_reach:
                n = add_reach_region(viewer.user_scn)
                print(f"Reachable region drawn ({n} visual geoms) from {REACH_PATH.name}")
        if args.experiment == "set":
            print("Drag the red target: double-click it, then Ctrl + right-drag.")
    data.mocap_pos[mocap] = reference(0.0, args)[0]

    log, next_ctrl, next_print, diag = [], 0.0, 0.0, {}
    wall0 = time.perf_counter()
    try:
        while data.time < duration and (viewer is None or viewer.is_running()):
            t = data.time
            if t + 1e-12 >= next_ctrl:
                while next_ctrl <= t + 1e-12:
                    next_ctrl += period
                if viewer is not None and args.experiment == "set":
                    with viewer.lock():
                        pos, vel, acc = data.mocap_pos[mocap].copy(), np.zeros(3), np.zeros(3)
                else:
                    pos, vel, acc = reference(t, args)
                    data.mocap_pos[mocap] = pos
                u, diag = controller(pos, vel, acc)
                ee = data.site_xpos[site_id].copy()
                log.append([t, *ee, *pos, float(np.linalg.norm(pos - ee)), data.ncon,
                            diag["cbf_min"], diag["cbf_active"], diag["cbf_slack"],
                            diag["V"], diag["delta"], diag.get("Vdot_cert", np.nan),
                            diag.get("Vdot_phys_est", np.nan), diag.get("unact_force", np.nan),
                            diag.get("qdd_gap", np.nan), diag["sigma_min_B"], diag["cond_B"],
                            diag["t_ctrl"], *u])
                if t >= next_print:
                    next_print += args.print_every
                    print(f"t={t:5.2f}s  ee={np.array2string(ee, precision=3)}  "
                          f"err={log[-1][7] * 1e3:6.1f} mm  V={diag['V']:.3g}  "
                          f"δ={diag['delta']:.3g}  contacts={data.ncon}"
                          + (f"  min gap-margin={diag['cbf_min'] * 1e3:.2f} mm "
                             f"({diag['cbf_active']} active)" if gains.cbf else ""))
            mujoco.mj_step(model, data)
            if viewer is not None:
                viewer.sync()
                if args.realtime:
                    time.sleep(dt)
    except KeyboardInterrupt:
        print("Interrupted")
    finally:
        if viewer is not None:
            viewer.close()

    if not log:
        return
    arr = np.asarray(log)
    errs, tctrl = arr[:, 7], arr[:, 20]
    print(f"Simulated {data.time:.2f}s in {time.perf_counter() - wall0:.1f}s wall; "
          f"final error {errs[-1] * 1e3:.2f} mm; mean |e| over last second "
          f"{errs[arr[:, 0] > arr[-1, 0] - 1.0].mean() * 1e3:.2f} mm; "
          f"controller {np.mean(tctrl) * 1e3:.2f} ms/call; steps with contact "
          f"{np.mean(arr[:, 8] > 0) * 100:.1f}%")
    out = Path(args.csv or f"results/helix_clf_{args.experiment}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "ee_x", "ee_y", "ee_z", "target_x", "target_y", "target_z",
                    "error_m", "ncon", "cbf_min_gap_minus_margin_m", "cbf_active",
                    "cbf_slack_max", "V", "delta", "Vdot_cert", "Vdot_phys_est", "unact_force_norm",
                    "qdd_gap_norm", "sigma_min_B", "cond_B", "t_ctrl_s",
                    *[f"u_{name}" for name in plant.input_names]])
        w.writerows(arr.tolist())
    print(f"Trace saved to {out}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=MODELS, default="helix_tendon",
                   help="helix_tendon: helix_body_copy.xml, 9 cables, B(q) from the tendons. "
                        "helix_old: robot.py's helix (helix_horz_control.xml), 36 joint motors "
                        "driven by 9 inputs through robot.py's constant block B, its passive "
                        "stiffness/damping 0.2 and its dynamics constraint h = qfrc_bias + "
                        "qfrc_passive")
    p.add_argument("--xml", type=Path, default=None, help="override the model's XML")
    p.add_argument("--passive-sign", type=int, choices=(-1, 1), default=None,
                   help="h = qfrc_bias + sign * qfrc_passive (default: -1 for helix_tendon, "
                        "robot.py's +1 for helix_old)")
    p.add_argument("--experiment", choices=("set", "sequence", "tracking"), default="set")
    p.add_argument("--target", type=float, nargs=3, metavar=("X", "Y", "Z"))
    p.add_argument("--omega", type=float, default=1.0, help="tracking rate (rad/s)")
    p.add_argument("--duration", type=float, default=None, help="seconds (default 6)")
    p.add_argument("--settle", type=float, default=None,
                   help="gravity settle time (s); default 2 for helix_tendon, 0 for helix_old")
    p.add_argument("--timestep", type=float, default=None, help="override the XML timestep")
    p.add_argument("--control-rate", type=float, default=None, help="Hz (default: preset)")
    p.add_argument("--preset", choices=tuple(PRESETS), default=None,
                   help="tuned: settings that converge on helix_tendon (its default); "
                        "robotpy: robot.py's helix + id_clf_qp settings (helix_old's default); "
                        "pipeline: the older approximation of those. Flags below override it.")
    p.add_argument("--task-dim", type=int, choices=(3, 6), default=None)
    p.add_argument("--kp", type=float, default=None)
    p.add_argument("--epsilon", type=float, default=None)
    p.add_argument("--reg-qdd", type=float, default=None)
    p.add_argument("--reg-u", type=float, default=None)
    p.add_argument("--horizon", type=float, default=None,
                   help="Δ in s: plan with M + ΔD + Δ²K (0 = instantaneous dynamics)")
    p.add_argument("--constraint-aware", action="store_true",
                   help="fold the constraint-force response ∂f_c/∂u into B (9 extra forward calls)")
    p.add_argument("--beta", type=float, default=100.0)
    p.add_argument("--reg-unact", type=float, default=0.0)
    p.add_argument("--unact-form", choices=("accel", "rows"), default="accel")
    p.add_argument("--full-id", action="store_true", help="enforce all nv ID rows")
    p.add_argument("--constant-B", action="store_true",
                   help="ablation: freeze B(q) and T(q) at the settled rest pose")
    p.add_argument("--constraint-forces", action="store_true",
                   help="add the measured joint-limit and friction-loss forces to h")
    p.add_argument("--contact-forces", action="store_true",
                   help="add all measured constraint forces to h, contacts included")
    p.add_argument("--cbf", action=argparse.BooleanOptionalAction, default=None,
                   help="axial-contact control barrier function (keeps the coils apart)")
    p.add_argument("--cbf-on", choices=("physical", "plan"), default="physical")
    p.add_argument("--cbf-margin", type=float, default=-0.0, help="m")
    p.add_argument("--cbf-activation", type=float, default=0.015, help="m")
    p.add_argument("--cbf-alpha", type=float, default=20, help="1/s, both ECBF poles")
    p.add_argument("--reg-cbf", type=float, default=1e3, help="weight on the CBF slack")
    p.add_argument("--comp-scale", type=float, default=1.0,
                   help="scale the compression slides' stiffness and damping")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--realtime", action="store_true", help="pace the viewer to real time")
    p.add_argument("--show-reach", action="store_true",
                   help="draw the measured reachable region of the tip in the viewer")
    p.add_argument("--print-every", type=float, default=0.5)
    p.add_argument("--csv", default=None)
    args = p.parse_args()
    if args.preset is None:
        args.preset = DEFAULT_PRESET[args.model]
    if args.settle is None:
        args.settle = DEFAULT_SETTLE[args.model]
    for key, value in PRESETS[args.preset].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.horizon < 0:
        p.error("--horizon must be nonnegative")
    if args.epsilon <= 0 or args.control_rate <= 0 or args.kp <= 0 or args.beta < 0:
        p.error("epsilon, control rate and Kp must be positive; beta nonnegative")
    if args.experiment == "tracking" and args.beta > 0:
        p.error("the kinetic-energy CLF assumes a stationary target; use --beta 0 for tracking")
    return args


if __name__ == "__main__":
    run(parse_args())
