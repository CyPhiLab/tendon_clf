import sys, numpy as np, mujoco
_R = __import__('pathlib').Path(__file__).resolve().parents[2]; __import__('os').chdir(_R); sys.path.insert(0, str(_R)); sys.path.insert(0, str(_R / 'tools'))
import robot as rm
from controllers.id_clf_qp import IDCLFQPController
from id_clf_qp_u import IDCLFQPUController
from sequence_targets import SEQUENCE_TARGETS
r = rm.Robot('spirob_horz', 'id_clf_qp'); m, d = r.model, r.data
r.initialize_simulation_state()
target = SEQUENCE_TARGETS['spirob_horz'][1].copy()
prev = None; c = IDCLFQPController()
for k in range(int(12.0 / m.opt.timestep)):
    mujoco.mj_forward(m, d); r.update_kinematics()
    tv, ta, tw = r.compute_target_data('set', target)
    res = c(r, tv, ta, tw, prev); prev = res.previous_solution; mujoco.mj_step(m, d)
q0, v0 = d.qpos.copy(), d.qvel.copy()
# --- (1) sensitivity of u to a generalized-force perturbation along each mass-matrix eigenvector
mujoco.mj_forward(m, d); r.update_input_matrix()
M = r.get_mass_matrix(); J = r.get_jacobian(); B = r.B; nv, nu = m.nv, r.nu
lam, Vm = np.linalg.eigh(M)
w, rq, ru = r.reg_task_acc, r.reg_qdd, r.reg_u
E = np.linalg.pinv(B) @ M
H = w * J.T @ J + rq * np.eye(nv) + ru * E.T @ E
G_rel = (np.eye(nu) - ru * E @ np.linalg.solve(H, E.T)) @ np.linalg.pinv(B)          # du/dh, relaxed
A_q = np.linalg.solve(M, B); A_y = J @ A_q
Nf = w * A_y.T @ A_y + rq * A_q.T @ A_q + ru * np.eye(nu)
G_full = np.linalg.solve(Nf, w * A_y.T @ J @ np.linalg.inv(M) + rq * A_q.T @ np.linalg.inv(M))   # du/dh, full ID
sens = lambda G: np.array([np.linalg.norm(G @ Vm[:, i]) for i in range(nv)])
sr, sf = sens(G_rel), sens(G_full)
print('|du/dh| along mass-matrix eigenvectors (unit generalized force), table weights:')
for idx, lab in ((range(0, 5), 'lightest 5 modes'), (range(nv//2-2, nv//2+3), 'middle 5'), (range(nv-5, nv), 'heaviest 5')):
    idx = list(idx)
    print(f'   {lab:17s} eig(M) {lam[idx[0]]:.1e}..{lam[idx[-1]]:.1e} | relaxed {sr[idx].mean():.3g} | full ID {sf[idx].mean():.3g} | ratio {sf[idx].mean()/sr[idx].mean():.1f}x')
print(f'   fraction of h-sensitivity that lies in null(B^T) (unactuated force directions): '
      f'relaxed {np.linalg.norm(G_rel @ (np.eye(nv) - B @ np.linalg.pinv(B))) / np.linalg.norm(G_rel):.2e}, '
      f'full ID {np.linalg.norm(G_full @ (np.eye(nv) - B @ np.linalg.pinv(B))) / np.linalg.norm(G_full):.3f}')
# --- (2) near-exact inversion with h replaced by its actuated part P_B h (unactuated forces hidden)
orig_b, orig_p = r.get_bias_forces, r.get_passive_forces
def proj(on):
    if on:
        r.get_bias_forces = lambda: (lambda hh: B_now() @ np.linalg.pinv(B_now()) @ hh)(orig_b() + orig_p())
        r.get_passive_forces = lambda: np.zeros(nv)
    else:
        r.get_bias_forces, r.get_passive_forces = orig_b, orig_p
B_now = lambda: r.B
for name, on in (('full PD inversion Kp=20', False), ('full PD inversion Kp=20, h -> P_B h', True)):
    for k, v in {'reg_qdd': 0.0, 'reg_u': 1e-6, 'Kp': 20.0, 'Kd': 8.94}.items(): setattr(r, k, v)
    ctrl = IDCLFQPUController(task_cost=True, use_clf=False)
    d.qpos[:] = q0; d.qvel[:] = v0; prev = None; E_ = []; V_ = []
    proj(on)
    for k in range(3000):
        mujoco.mj_forward(m, d); r.update_kinematics()
        tv, ta, tw = r.compute_target_data('set', target + np.array([0.005, 0, 0]))
        res = ctrl(r, tv, ta, tw, prev); prev = res.previous_solution; mujoco.mj_step(m, d)
        E_.append(1e3 * np.linalg.norm(tw[:3])); V_.append(np.linalg.norm(d.qvel))
    proj(False)
    print(f'{name:40s} err at 0.2/1/3 s: {E_[200]:.2f} {E_[1000]:.2f} {E_[-1]:.2f} mm | max |qdot| {max(V_):.3f}')
