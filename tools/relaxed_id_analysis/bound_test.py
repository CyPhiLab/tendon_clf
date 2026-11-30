import sys, numpy as np, mujoco
_R = __import__('pathlib').Path(__file__).resolve().parents[2]; __import__('os').chdir(_R); sys.path.insert(0, str(_R)); sys.path.insert(0, str(_R / 'tools'))
import robot as rm
from controllers.id_clf_qp import IDCLFQPController
from sequence_targets import SEQUENCE_TARGETS
fric = sys.argv[1] == 'fric'
r = rm.Robot('spirob_horz', 'id_clf_qp'); m, d = r.model, r.data
if not fric: m.dof_frictionloss[:] = 0; m.tendon_frictionloss[:] = 0
r.initialize_simulation_state()
target = SEQUENCE_TARGETS['spirob_horz'][1].copy()
prev = None; c = IDCLFQPController()
for k in range(int(15.0 / m.opt.timestep)):
    mujoco.mj_forward(m, d); r.update_kinematics()
    tv, ta, tw = r.compute_target_data('set', target)
    res = c(r, tv, ta, tw, prev); prev = res.previous_solution; mujoco.mj_step(m, d)
q0, v0 = d.qpos.copy(), d.qvel.copy(); rdl = r.reg_dl
for name, reg_dl in (('relaxed with CLF', rdl), ('relaxed, CLF off (reg_dl=1e-9)', 1e-9)):
    r.reg_dl = reg_dl; d.qpos[:] = q0; d.qvel[:] = v0; prev = None; ctrl = IDCLFQPController(); E = []; lam = []
    for k in range(int(20.0 / m.opt.timestep)):
        mujoco.mj_forward(m, d); r.update_kinematics()
        tv, ta, tw = r.compute_target_data('set', target)
        res = ctrl(r, tv, ta, tw, prev); prev = res.previous_solution; mujoco.mj_step(m, d)
        E.append(1e3 * np.linalg.norm(tw[:3])); lam.append(2 * reg_dl * float(prev['dl'][0]))
    E = np.array(E); L = np.array(lam)
    win = lambda a, b: E[int(a/m.opt.timestep):int(b/m.opt.timestep)]
    print(f'{"friction" if fric else "no friction"} | {name:32s} max error in 0-2/2-5/5-10/10-20 s: '
          + ' '.join(f'{win(a,b).max():7.3f}' for a, b in ((0,2),(2,5),(5,10),(10,20))) + ' mm'
          + f' | median lambda {np.median(L):.3g}')
r.reg_dl = rdl
