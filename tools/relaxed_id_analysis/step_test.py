"""From the relaxed equilibrium, step the target by 5 mm (x, y, z) and run each controller 8 s."""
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
h0 = r.get_bias_forces() + r.get_passive_forces()
orig_bias, orig_pass = r.get_bias_forces, r.get_passive_forces
def frozen(on):
    # freeze h (as used by the controllers' dynamics) at its value at the start state
    if on:
        r.get_bias_forces = lambda: h0.copy(); r.get_passive_forces = lambda: np.zeros_like(h0)
    else:
        r.get_bias_forces = orig_bias; r.get_passive_forces = orig_pass
def project_h(on):
    # give a controller only the actuated part of h: P_B h (drop the unactuated generalized forces)
    if on:
        def hb():
            hh = orig_bias() + orig_pass(); B = r.B; return B @ np.linalg.pinv(B) @ hh
        r.get_bias_forces = hb; r.get_passive_forces = lambda: np.zeros(m.nv)
    else:
        r.get_bias_forces = orig_bias; r.get_passive_forces = orig_pass
variants = {
  'relaxed':                         (IDCLFQPController, {}, None),
  'relaxed, h frozen':               (IDCLFQPController, {}, 'frozen'),
  'full PD+CLF':                     (lambda: IDCLFQPUController(task_cost=True), {}, None),
  'full PD+CLF, h -> P_B h':         (lambda: IDCLFQPUController(task_cost=True), {}, 'proj'),
  'full PD only, h -> P_B h':        (lambda: IDCLFQPUController(task_cost=True, use_clf=False), {}, 'proj'),
}
for dv, lab in ((np.array([1, 0, 0]), '+x'), (np.array([0, 1, 0]), '+y'), (np.array([0, 0, 1]), '+z')):
    tgt = target + 0.005 * dv
    for name, (mk, kw, mode) in variants.items():
        frozen(mode == 'frozen'); project_h(mode == 'proj') if mode != 'frozen' else None
        d.qpos[:] = q0; d.qvel[:] = v0; prev = None; ctrl = mk(); errs = []
        for k in range(int(T / m.opt.timestep)):
            mujoco.mj_forward(m, d); r.update_kinematics()
            tv, ta, tw = r.compute_target_data('set', tgt)
            res = ctrl(r, tv, ta, tw, prev); prev = res.previous_solution; mujoco.mj_step(m, d)
            if k % 500 == 0: errs.append(1e3 * np.linalg.norm(tw[:3]))
        frozen(False); project_h(False)
        print(f'  step {lab}  {name:28s} error mm every 0.5 s: {np.round(errs[::2], 2)}  final {errs[-1]:.2f}')
