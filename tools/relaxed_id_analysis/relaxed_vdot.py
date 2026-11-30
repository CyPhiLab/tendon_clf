import sys, numpy as np
_R = __import__('pathlib').Path(__file__).resolve().parents[2]; __import__('os').chdir(_R); sys.path.insert(0, str(_R))
import utils, robot as rm, controllers.id_clf_qp as mod
keep = []
class R(rm.Robot):
    def __init__(s, *a, **k): super().__init__(*a, **k); keep.append(s)
utils.Robot = R
cap = {}
orig_solve = mod.daqp.solve
class D:
    @staticmethod
    def solve(H, g, A, b, bl, sense, **kw):
        out = orig_solve(H, g, A, b, bl, sense, **kw); cap.update(A0=A[0].copy(), b0=b[0], z=out[0]); return out
mod.daqp = D
orig_call = mod.IDCLFQPController.__call__
rec = []
def call(self, robot, *a, **k):
    res = orig_call(self, robot, *a, **k)
    if cap.get('z') is None: return res
    nv, nu = robot.model.nv, robot.nu
    z = cap['z']; qdd, u, dl = z[:nv], z[nv:nv+nu], z[nv+nu]
    A0, b0 = cap['A0'], cap['b0']
    M = robot.get_mass_matrix(); h = robot.get_bias_forces() + robot.get_passive_forces()
    qdd_phys = np.linalg.solve(M, robot.B @ u - h)
    V = res.lyapunov_value; need = V / robot.e                 # required decrease rate V/e
    vd_rel = A0[:nv] @ qdd + A0[nv:nv+nu] @ u - b0 - need       # planned Vdot (relaxed)
    vd_phy = A0[:nv] @ qdd_phys + A0[nv:nv+nu] @ u - b0 - need  # Vdot along the real dynamics
    lam = 2 * robot.reg_dl * dl                                 # KKT: lambda = 2 rho delta
    rec.append((robot.data.time, V, need, vd_rel, vd_phy, lam, dl))
    return res
mod.IDCLFQPController.__call__ = call
utils.IDCLFQPController = mod.IDCLFQPController
logs = utils.simulate_model(headless=True, control_scheme='id_clf_qp', experiment='sequence', model_name=sys.argv[1])
r = np.array(rec); t = r[:, 0] - r[0, 0]
V = r[:, 1]
print(f'== {sys.argv[1]} (original id_clf_qp)')
for k in range(5):
    m = (t >= 10*k + 0.05) & (t < 10*k + 10)
    _, Vk, need, vr, vp, lam, dl = r[m].T
    act = vr > -need * (1 - 1e-6)             # CLF row active (planned Vdot at the bound or above)
    # realised Vdot by finite differences of the logged V (within the hold)
    vfd = np.gradient(Vk, t[m])
    print(f' P{k+1}: CLF active {100*act.mean():5.1f}% | planned Vdot/(V/e) med {np.median(vr/need):+.2f} | '
          f'physical Vdot/(V/e) med {np.median(vp/need):+.3f} (neg at {100*np.mean(vp<0):4.1f}%) | '
          f'realised Vdot/(V/e) med {np.median(vfd/need):+.3f} | lambda med {np.median(lam):.3g} | delta med {np.median(dl):.2g}')
