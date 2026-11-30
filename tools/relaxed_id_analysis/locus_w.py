import sys, numpy as np, mujoco
_R = __import__('pathlib').Path(__file__).resolve().parents[2]; __import__('os').chdir(_R); sys.path.insert(0, str(_R)); sys.path.insert(0, str(_R / 'tools'))
import robot as rm
from controllers.id_clf_qp import IDCLFQPController
from id_clf_qp_u import IDCLFQPUController
from sequence_targets import SEQUENCE_TARGETS
r = rm.Robot('spirob_horz', 'id_clf_qp'); m, d = r.model, r.data
m.dof_frictionloss[:] = 0; m.tendon_frictionloss[:] = 0
r.initialize_simulation_state()
target = SEQUENCE_TARGETS['spirob_horz'][1].copy()
prev = None; c = IDCLFQPController()
for k in range(int(15.0 / m.opt.timestep)):
    mujoco.mj_forward(m, d); r.update_kinematics()
    tv, ta, tw = r.compute_target_data('set', target)
    res = c(r, tv, ta, tw, prev); prev = res.previous_solution; mujoco.mj_step(m, d)
xs = np.r_[d.qpos.copy(), d.qvel.copy()]; nv = m.nv; dt = m.opt.timestep
base = {k: getattr(r, k) for k in ('reg_task_acc', 'reg_qdd', 'reg_u', 'Kp', 'Kd')}
def step(ctrl, x):
    d.qpos[:] = x[:nv]; d.qvel[:] = x[nv:]; mujoco.mj_forward(m, d); r.update_kinematics()
    tv, ta, tw = r.compute_target_data('set', target)
    ctrl(r, tv, ta, tw, None); mujoco.mj_step(m, d)
    return np.r_[d.qpos.copy(), d.qvel.copy()]
def pole(ctrl):
    Jd = np.zeros((2*nv, 2*nv)); eps = 1e-6
    for i in range(2*nv):
        e_ = np.zeros(2*nv); e_[i] = eps
        Jd[:, i] = (step(ctrl, xs + e_) - step(ctrl, xs - e_)) / (2*eps)
    ev = np.linalg.eigvals(Jd); s = np.log(ev.astype(complex)) / dt
    i = np.argmax(s.real); return s[i]
for kind in ('full PD (no CLF)', 'relaxed'):
    for wt in (0.05, 0.5, 5.0, 50.0, 500.0):
        for k, v in base.items(): setattr(r, k, v)
        r.reg_task_acc = wt
        ctrl = IDCLFQPUController(task_cost=True, use_clf=False) if kind.startswith('full') else IDCLFQPController()
        s = pole(ctrl)
        print(f'  {kind:18s} task weight w={wt:<6}: most unstable closed-loop pole s = {s.real:+8.3f} {s.imag:+7.2f}j')
