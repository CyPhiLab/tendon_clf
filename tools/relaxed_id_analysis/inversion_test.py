"""5 mm target step from the relaxed equilibrium; full ID as (near) exact task inversion vs relaxed.
Logs task error, internal velocity, inputs, saturation."""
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
prev = None; c = IDCLFQPController()
for k in range(int(12.0 / m.opt.timestep)):
    mujoco.mj_forward(m, d); r.update_kinematics()
    tv, ta, tw = r.compute_target_data('set', target)
    res = c(r, tv, ta, tw, prev); prev = res.previous_solution; mujoco.mj_step(m, d)
q0, v0 = d.qpos.copy(), d.qvel.copy()
base = {k: getattr(r, k) for k in ('beta', 'reg_qdd', 'reg_u', 'reg_task_acc', 'Kp', 'Kd', 'e', 'reg_dl')}
lb, ub = r.lower_bounds, r.upper_bounds
for spec in sys.argv[4:]:
    name, kind, kw = spec.split('|'); kw = eval(kw or '{}')
    for k, v in base.items(): setattr(r, k, v)
    for k, v in kw.items(): setattr(r, k, v)
    r._setup_clf_matrices()
    ctrl = {'relaxed': IDCLFQPController(), 'fullpd': IDCLFQPUController(task_cost=True, use_clf=False)}[kind]
    d.qpos[:] = q0; d.qvel[:] = v0; prev = None; rows = []
    tgt = target + 0.005 * np.array([1.0, 0, 0])
    for k in range(int(T / m.opt.timestep)):
        mujoco.mj_forward(m, d); r.update_kinematics()
        tv, ta, tw = r.compute_target_data('set', tgt)
        res = ctrl(r, tv, ta, tw, prev); prev = res.previous_solution
        if k % 250 == 0:
            u = res.control_input
            rows.append((d.time, 1e3*np.linalg.norm(tw[:3]), np.linalg.norm(d.qvel), np.round(u, 2), np.sum(np.isclose(u, lb) | np.isclose(u, ub))))
        mujoco.mj_step(m, d)
        if not np.isfinite(d.qvel).all() or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number: rows.append((d.time, np.nan, np.nan, None, -1)); break
    print(f'== {name}')
    t0 = rows[0][0]
    for t, e, v, u, ns in rows[::2]:
        print(f'   t {t-t0:5.2f}s  err {e:8.2f} mm  |qdot| {v:8.3f}  u {u}  #sat {ns}')
