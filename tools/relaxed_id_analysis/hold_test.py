"""Start every controller exactly at the relaxed controller's equilibrium (fixed target) and watch
whether it stays. Ground truth for local (in)stability, no finite differences."""
import sys, numpy as np, mujoco
_R = __import__('pathlib').Path(__file__).resolve().parents[2]; __import__('os').chdir(_R); sys.path.insert(0, str(_R)); sys.path.insert(0, str(_R / 'tools'))
import robot as rm
from controllers.id_clf_qp import IDCLFQPController
from id_clf_qp_u import IDCLFQPUController
from sequence_targets import SEQUENCE_TARGETS
robot_name = sys.argv[1]; hold = int(sys.argv[2]); T = float(sys.argv[3])
r = rm.Robot(robot_name, 'id_clf_qp'); m, d = r.model, r.data
r.initialize_simulation_state()
target = SEQUENCE_TARGETS[robot_name][hold].copy()
def run(ctrl, T, prev=None, rec=False):
    out = []
    for k in range(int(T / m.opt.timestep)):
        mujoco.mj_forward(m, d); r.update_kinematics()
        tv, ta, tw = r.compute_target_data('set', target)
        res = ctrl(r, tv, ta, tw, prev); prev = res.previous_solution; mujoco.mj_step(m, d)
        if rec: out.append((d.time, np.linalg.norm(tw[:3]), np.linalg.norm(res.control_input)))
    return prev, np.array(out)
prev, _ = run(IDCLFQPController(), 12.0)
q0, v0, t0 = d.qpos.copy(), d.qvel.copy(), d.time
base = {k: getattr(r, k) for k in ('beta', 'reg_qdd', 'reg_u', 'reg_task_acc', 'Kp', 'Kd', 'e', 'reg_dl')}
print(f'{robot_name} hold {hold+1}: start error {1e3*np.linalg.norm(target - d.site_xpos[m.site(r.task_site_name).id]):.3f} mm')
for spec in sys.argv[4:]:
    name, kind, kw = spec.split('|'); kw = eval(kw or '{}')
    for k, v in base.items(): setattr(r, k, v)
    for k, v in kw.items(): setattr(r, k, v)
    r._setup_clf_matrices()
    d.qpos[:] = q0; d.qvel[:] = v0; d.time = t0; d.act[:] = 0 if m.na else d.act
    ctrl = {'relaxed': IDCLFQPController(), 'full': IDCLFQPUController(task_cost=True),
            'fullpd': IDCLFQPUController(task_cost=True, use_clf=False),
            'fullimp': IDCLFQPUController(task_cost=True, implicit_mass=True),
            'clfonly': IDCLFQPUController()}[kind]
    _, o = run(ctrl, T, rec=True)
    tt = o[:, 0] - o[0, 0]
    pick = [np.argmin(np.abs(tt - s)) for s in (0.01, 0.1, 0.5, 1, 2, 5, T - 0.01) if s <= T]
    print(f'  {name:30s} error mm at t=' + '  '.join(f'{tt[i]:.2f}:{1e3*o[i,1]:7.2f}' for i in pick) +
          f'   |u| end {o[-1,2]:.3f}')
