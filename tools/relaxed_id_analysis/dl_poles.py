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
print(f'relaxed equilibrium (no friction): error {1e3*np.linalg.norm(tw[:3]):.3f} mm, |qdot| {np.linalg.norm(d.qvel):.2e}')
def step(ctrl, x):
    d.qpos[:] = x[:nv]; d.qvel[:] = x[nv:]; mujoco.mj_forward(m, d); r.update_kinematics()
    tv, ta, tw = r.compute_target_data('set', target)
    ctrl(r, tv, ta, tw, None); mujoco.mj_step(m, d)
    return np.r_[d.qpos.copy(), d.qvel.copy()]
for name, ctrl in (('relaxed (original)', IDCLFQPController()), ('full ID + PD + CLF', IDCLFQPUController(task_cost=True)),
                   ('full ID + PD + CLF, implicit M', IDCLFQPUController(task_cost=True, implicit_mass=True))):
    for eps in (1e-6, 1e-5):
        Jd = np.zeros((2*nv, 2*nv))
        for i in range(2*nv):
            e_ = np.zeros(2*nv); e_[i] = eps
            Jd[:, i] = (step(ctrl, xs + e_) - step(ctrl, xs - e_)) / (2*eps)
        ev = np.linalg.eigvals(Jd); i = np.argmax(np.abs(ev))
        s = np.log(ev[i]) / dt      # equivalent continuous-time pole
        print(f'  {name:32s} eps {eps:.0e}: spectral radius {np.abs(ev[i]):.6f} -> s = {s.real:+.3f} {s.imag:+.2f}j  '
              f'(#unstable {int(np.sum(np.abs(ev) > 1 + 1e-9))})')
