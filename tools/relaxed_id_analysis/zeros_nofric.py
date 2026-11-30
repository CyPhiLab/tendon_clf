import sys, numpy as np, mujoco, scipy.linalg as sla
_R = __import__('pathlib').Path(__file__).resolve().parents[2]; __import__('os').chdir(_R); sys.path.insert(0, str(_R)); sys.path.insert(0, str(_R / 'tools'))
import robot as rm
from controllers.id_clf_qp import IDCLFQPController
from id_clf_qp_u import IDCLFQPUController
from sequence_targets import SEQUENCE_TARGETS
r = rm.Robot('spirob_horz', 'id_clf_qp'); m, d = r.model, r.data
m.dof_frictionloss[:] = 0; m.tendon_frictionloss[:] = 0
r.initialize_simulation_state()
print('constraint rows after removing friction:', d.nefc)
hold = int(sys.argv[1]) if len(sys.argv) > 1 else 1
target = SEQUENCE_TARGETS['spirob_horz'][hold].copy()
prev = None; c = IDCLFQPController()
for k in range(int(12.0 / m.opt.timestep)):
    mujoco.mj_forward(m, d); r.update_kinematics()
    tv, ta, tw = r.compute_target_data('set', target)
    res = c(r, tv, ta, tw, prev); prev = res.previous_solution; mujoco.mj_step(m, d)
q0, v0, u0 = d.qpos.copy(), d.qvel.copy(), res.control_input.copy()
print(f'hold {hold+1}: relaxed error {1e3*np.linalg.norm(tw[:3]):.3f} mm, nefc {d.nefc}')
nv, nu = m.nv, r.nu; site = m.site(r.task_site_name).id
def f(q, v, u):
    d.qpos[:] = q; d.qvel[:] = v; r.apply_control_input(u); mujoco.mj_forward(m, d)
    return d.qacc.copy(), d.site_xpos[site].copy()
eps = 1e-6; z0 = np.zeros(nv)
Aqq = np.zeros((nv, nv)); Aqv = np.zeros((nv, nv)); Bu = np.zeros((nv, nu)); C = np.zeros((3, nv))
for i in range(nv):
    e_ = np.zeros(nv); e_[i] = eps
    (ap, yp), (am, ym) = f(q0 + e_, z0, u0), f(q0 - e_, z0, u0)
    Aqq[:, i] = (ap - am) / (2*eps); C[:, i] = (yp - ym) / (2*eps)
    Aqv[:, i] = (f(q0, z0 + e_, u0)[0] - f(q0, z0 - e_, u0)[0]) / (2*eps)
for j in range(nu):
    e_ = np.zeros(nu); e_[j] = eps
    Bu[:, j] = (f(q0, z0, u0 + e_)[0] - f(q0, z0, u0 - e_)[0]) / (2*eps)
A = np.block([[np.zeros((nv, nv)), np.eye(nv)], [Aqq, Aqv]]); Bs = np.r_[np.zeros((nv, nu)), Bu]; Cs = np.c_[C, np.zeros((3, nv))]
poles = np.linalg.eigvals(A)
print(f'open-loop poles: max Re {poles.real.max():+.4g}')
# zeros via the zero dynamics directly: y = C q, relative degree 2 (C Aqq.. ) -> CB = 0, C A B = C Bu (3x3)
CAB = C @ Bu
print('C A B (instantaneous input -> tip acceleration) singular values:', np.round(np.linalg.svd(CAB, compute_uv=False), 4))
# zero dynamics matrix: project the dynamics onto the null space of the output and its derivative
# with the input chosen to keep y = ydot = 0: u = -(C Bu)^{-1} C (Aqq q + Aqv v)
K = -np.linalg.solve(CAB, np.c_[C @ Aqq, C @ Aqv])
Acl = A + Bs @ K
Nq = sla.null_space(C)                         # q directions with y = 0 (nv - 3)
Z = sla.block_diag(Nq, Nq)                     # states with y = 0 and ydot = 0
Azd = np.linalg.pinv(Z) @ Acl @ Z
zd = np.linalg.eigvals(Azd)
print(f'zero dynamics ({zd.size} eigenvalues): max Re {zd.real.max():+.4g}; # with Re > 0: {int(np.sum(zd.real > 1e-6))}')
print('  largest-Re zero-dynamics eigenvalues:', np.round(zd[np.argsort(-zd.real)][:6], 4))
# --- inverse-response check on the linear model: output/input directions of the RHP zero
zr = zd.real.max()
pencil_M = np.block([[A, Bs], [Cs, np.zeros((3, nu))]])
pencil_N = sla.block_diag(np.eye(A.shape[0]), np.zeros((3, nu)))
# left zero direction [x_l; w]: [x_l; w]^T (pencil_M - z pencil_N) = 0
Lm = (pencil_M - zr * pencil_N).T
ns = sla.null_space(Lm, rcond=1e-9)
if ns.shape[1]:
    w = ns[A.shape[0]:, 0]; w = w / np.linalg.norm(w)
    v = (w @ C @ Bu); v = v / np.linalg.norm(v)            # input that accelerates w'y the fastest initially
    dt = 1e-3; Phi = sla.expm(np.block([[A, Bs @ v[:, None]], [np.zeros((1, A.shape[0] + 1))]]) * dt)
    x = np.zeros(A.shape[0] + 1); x[-1] = 1.0; ys = []
    for k in range(3000):
        x = Phi @ x; ys.append(w @ (Cs @ x[:-1]))
    ys = np.array(ys)
    print(f'RHP zero {zr:.2f}: step of the input along v; output w^T y at 5/20/50/200/1000/3000 ms (x1e3): '
          + ' '.join(f'{1e3*ys[i]:+.4f}' for i in (4, 19, 49, 199, 999, 2999)))
