"""Checks for the singular-perturbation (equilibrium-manifold) stability argument of the relaxed
ID-CLF-QP, on the friction-free SpiRob, at the relaxed controller's equilibrium for one set point.

Split the relaxed input as u = u0 + u_corr with u0(q, qdot) = B^+ h(q, qdot) (actuated-force
cancellation) and u_corr = u - u0 (PD + CLF + regularisation). The cancellation-only closed loop is
    M qdd = -(I - P_B) h,    P_B = B B^+,
whose equilibria form the manifold R(q) = (I - P_B(q)) h(q, 0) = 0 (dimension m = nu).

  Check 1  transverse stiffness: nullity of dR/dq (expect m) and the transverse block positive
           definite; eigenvalues of the cancellation-only linearisation: m (or 2m) at ~0 for the
           manifold directions, the rest stable.
  Check 2  reduced (slow) system: linearise A(alpha) = A_plant + B (K0 + alpha K_corr); for small
           alpha the eigenvalues that start at 0 move as alpha * gamma_i, gamma_i = reduced-system
           eigenvalues (need Re < 0). Also: at an equilibrium u_corr = 0; that forces e = 0 locally
           iff d u_corr / dq restricted to the manifold tangent is nonsingular.
  Check 3  critical gain alpha* where A(alpha) first loses stability (alpha = 1 is the controller as
           configured), and the same for task weight w = 0.05.

usage: python manifold_checks.py HOLD [reg_task_acc]
"""
import os
import sys
from pathlib import Path

import numpy as np
import mujoco
import scipy.linalg as sla

_R = Path(__file__).resolve().parents[2]
os.chdir(_R)   # robot.py loads models by relative path
sys.path.insert(0, str(_R))
import robot as rm                                         # noqa: E402
from controllers.id_clf_qp import IDCLFQPController        # noqa: E402
from sequence_targets import SEQUENCE_TARGETS              # noqa: E402

hold = int(sys.argv[1])
w_task = float(sys.argv[2]) if len(sys.argv) > 2 else None
r = rm.Robot('spirob_horz', 'id_clf_qp'); m, d = r.model, r.data
m.dof_frictionloss[:] = 0; m.tendon_frictionloss[:] = 0
if w_task is not None:
    r.reg_task_acc = w_task
r.initialize_simulation_state()
target = SEQUENCE_TARGETS['spirob_horz'][hold].copy()
ctrl = IDCLFQPController(); prev = None
for k in range(int(20.0 / m.opt.timestep)):
    mujoco.mj_forward(m, d); r.update_kinematics()
    tv, ta, tw = r.compute_target_data('set', target)
    res = ctrl(r, tv, ta, tw, prev); prev = res.previous_solution; mujoco.mj_step(m, d)
q0 = d.qpos.copy(); nv, nu = m.nv, r.nu; z = np.zeros(nv)
tag = f'P{hold + 1}' + (f' w={w_task}' if w_task is not None else ' w=0.5 (paper)')
print(f'== {tag}: relaxed equilibrium error {1e3 * np.linalg.norm(tw[:3]):.3f} mm, |qdot| {np.linalg.norm(d.qvel):.1e}, '
      f'u {np.round(res.control_input, 3)} (bounds {r.lower_bounds[0]}..{r.upper_bounds[0]})')


def setx(q, v):
    d.qpos[:] = q; d.qvel[:] = v; mujoco.mj_forward(m, d); r.update_kinematics(); r.update_input_matrix()


def h_model(q, v):
    setx(q, v); return r.get_bias_forces() + r.get_passive_forces()


def u0(q, v):
    hh = h_model(q, v); return np.linalg.pinv(r.B) @ hh


def u_rel(q, v, tgt=target):
    setx(q, v); tv, ta, tw = r.compute_target_data('set', tgt)
    return IDCLFQPController()(r, tv, ta, tw, None).control_input.copy()


def qacc(q, v, u):
    d.qpos[:] = q; d.qvel[:] = v; r.apply_control_input(u); mujoco.mj_forward(m, d); return d.qacc.copy()


def jac_x(fun, eps=1e-6):
    f0 = fun(q0, z); out = np.zeros((f0.size, 2 * nv))
    for i in range(2 * nv):
        dx = np.zeros(2 * nv); dx[i] = eps
        out[:, i] = (fun(q0 + dx[:nv], z + dx[nv:]) - fun(q0 - dx[:nv], z - dx[nv:])) / (2 * eps)
    return out


u_star = u_rel(q0, z)
# plant linearisation (u held) and input matrix
Ap = jac_x(lambda q, v: np.r_[v, qacc(q, v, u_star)])
Bq = np.zeros((nv, nu))
for j in range(nu):
    du = np.zeros(nu); du[j] = 1e-6
    Bq[:, j] = (qacc(q0, z, u_star + du) - qacc(q0, z, u_star - du)) / 2e-6
Bs = np.r_[np.zeros((nv, nu)), Bq]
K0 = jac_x(u0)                     # cancellation part
Krel = jac_x(u_rel)                # whole relaxed controller
Kc = Krel - K0                     # correction part
print(f'   |u_corr| at the equilibrium {np.linalg.norm(u_star - u0(q0, z)):.2e}  (|u| {np.linalg.norm(u_star):.3f})')

# ---- Check 1: transverse stiffness
def Rq(q):
    hh = h_model(q, z); B = r.B; return hh - B @ np.linalg.pinv(B) @ hh
S = np.zeros((nv, nv))
for i in range(nv):
    dq = np.zeros(nv); dq[i] = 1e-6
    S[:, i] = (Rq(q0 + dq) - Rq(q0 - dq)) / 2e-6
sv = np.linalg.svd(S, compute_uv=False)
gap = sv[:-1] / np.maximum(sv[1:], 1e-300)
null_dim = int(np.sum(sv < 1e-6 * sv[0]))
U_, s_, Vt = np.linalg.svd(S)
T = Vt[nv - nu:].T                 # manifold tangent (smallest m right singular vectors)
N = Vt[:nv - nu].T                 # transverse directions
setx(q0, z); Mm = r.get_mass_matrix()
Str = N.T @ S @ N; Str_sym = 0.5 * (Str + Str.T)
print(f'   check 1: singular values of dR/dq: largest {sv[0]:.3g}, smallest {nu + 1} = {np.round(sv[-(nu + 1):], 8)}'
      f' -> numerical nullity {null_dim} (expect {nu})')
print(f'            transverse stiffness N^T dR/dq N: eig of sym part min {np.linalg.eigvalsh(Str_sym).min():+.3e}, '
      f'eig min Re {np.linalg.eigvals(Str).real.min():+.3e}  (positive = restoring)')
A0 = Ap + Bs @ K0
ev0 = np.linalg.eigvals(A0)
small = np.abs(ev0) < 1e-3 * np.abs(ev0).max() + 1e-3
print(f'            cancellation-only loop: {int(small.sum())} eigenvalues ~0 (manifold), '
      f'max Re of the rest {ev0[~small].real.max():+.4f}, those near 0: {np.round(np.sort_complex(ev0[small]), 5)}')

# ---- Check 2: reduced system (eigenvalues leaving 0 as alpha -> 0) and isolation of e = 0
def slow_eigs(alpha, k=2 * nu):
    ev = np.linalg.eigvals(Ap + Bs @ (K0 + alpha * Kc))
    return ev[np.argsort(np.abs(ev))][:k]
for a in (1e-3, 1e-2):
    g = slow_eigs(a) / a
    print(f'   check 2: alpha={a:g}: slowest eigenvalues / alpha = {np.round(np.sort_complex(g), 4)}')
Jt = (Kc[:, :nv]) @ T                                   # d u_corr / d q along the manifold
print(f'            d u_corr/dq on the manifold tangent: singular values {np.round(np.linalg.svd(Jt, compute_uv=False), 5)} '
      f'(nonsingular -> equilibria have u_corr = 0 only at the target, locally)')
site = m.site(r.task_site_name).id; setx(q0, z)
Jsite = np.zeros((3, nv)); mujoco.mj_jacSite(m, d, Jsite, None, site)
print(f'            tip Jacobian on the tangent J T: singular values {np.round(np.linalg.svd(Jsite @ T, compute_uv=False), 5)} '
      f'(nonsingular -> moving along the manifold moves the tip in all 3 directions)')

# ---- Check 3: critical alpha
def maxre(alpha):
    return np.linalg.eigvals(Ap + Bs @ (K0 + alpha * Kc)).real.max()
alphas = np.r_[1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
mr = np.array([maxre(a) for a in alphas])
print('   check 3: max Re(eig) vs alpha: ' + '  '.join(f'{a:g}:{v:+.4f}' for a, v in zip(alphas, mr)))
unst = np.nonzero(mr > 1e-6)[0]
if unst.size and unst[0] > 0:
    lo, hi = alphas[unst[0] - 1], alphas[unst[0]]
    for _ in range(30):
        mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if maxre(mid) <= 1e-6 else (lo, mid)
    print(f'            critical alpha* ~ {hi:.3f} (the configured controller is alpha = 1)')
elif not unst.size:
    print('            stable for every alpha tested')
else:
    print('            unstable already at the smallest alpha')
