"""Offline MJPC plan (SpiRob Track task, spirob_track_plan) of a feasible tip trajectory along a desired path.
Default (native): MJPC's own simulation is the plant. MJPC is built against MuJoCo 4.1.0 (tendon_clf's version) and its
task model is tendon_clf's SpiRob, so the plan replays on tendon_clf's plant (--check verifies it).
--stdio-plant: tendon_clf's MuJoCo 4.1 model (planning/spirob_mjtrajopt.make, stepped with mjtrajopt Sim as in
plan_path.py) is the plant and MJPC (spirob_track_plan --stdio) only plans from its state each tick; x_plan comes from
rerunning the commands from x0. Needed only when MJPC's MuJoCo differs from tendon_clf's (it did on the old 3.3.1 pin).
Writes plan.npz in planning/plan_path.py's format: t (uniform, control_dt), u (N,3) tendon commands held over each
tick, x_plan (N+1,3) tip, v_plan, a_plan (np.gradient of x_plan), xd (desired at t, zero-order hold), qpos (N+1,nq),
control_dt. --check replays u open loop on tendon_clf's MuJoCo 4.1 plant (planning/spirob_mjtrajopt.make + mjtrajopt
Sim.run) from its rest state and reports the tip difference.
Usage (tendon_clf repo root): uv run python -u planning/plan_mjpc.py results/planning/paths/{tuning,heldout}/NAME.npz [--threads 8] [--iters 1] [--t-end S] [--check] [--stdio-plant]
       uv run python -u <this> --check-only RUN_DIR/plan.npz"""
import argparse, os, subprocess, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
# spirob_track_plan from CyPhiLab/mujoco_mpc_cyphilab, branch spirob-track (MuJoCo 4.1.0); see planning/README.md.
BIN = Path(os.environ.get('MJPC_SPIROB_TRACK_BIN',
                          Path.home() / 'projects/mujoco_mpc_cyphilab/build/bin/spirob_track_plan'))
CONTROL_STEPS = 20   # x 1 ms physics = 0.02 s control_dt


TASK_XML = BIN.parent.parent / 'mjpc/tasks/spirob_track/task.xml'   # the build tree's copy; reset from --bin in __main__
ALIASES = {'tip': 'Tip Position', 'effort': 'Effort', 'qvel': 'Joint Velocity'}


def task_with_overrides(sets):
    """Write task.xml with --set overrides next to the original (so includes resolve); return (path, settings).
    KEY=VALUE: a <custom> numeric (e.g. sampling_trajectories=64, agent_horizon=1.5, agent_planner=5; added if absent);
    w.TERM=WEIGHT, norm.TERM=NORMTYPE, p.TERM="P1 [P2 ..]" for a cost term (TERM: tip, effort, qvel or its sensor name)."""
    import hashlib, xml.etree.ElementTree as ET
    if not sets:
        return None, {}
    tree = ET.parse(TASK_XML); root = tree.getroot()
    custom = root.find('custom'); users = {e.get('name'): e for e in root.iter('user')}
    done = {}
    for kv in sets:
        k, v = kv.split('=', 1); k, v = k.strip(), v.strip()
        if '.' in k:
            kind, term = k.split('.', 1); term = ALIASES.get(term, term)
            e = users[term]; u = e.get('user').split()
            if kind == 'w': u[1] = v
            elif kind == 'norm': u[0] = v
            elif kind == 'p': u = u[:4] + v.split()
            else: raise SystemExit(f'unknown override {k}')
            e.set('user', ' '.join(u))
        else:
            e = next((n for n in custom.iter('numeric') if n.get('name') == k), None)
            if e is None:
                e = ET.SubElement(custom, 'numeric', name=k)
            e.set('data', v)
        done[k] = v
    out = TASK_XML.parent / f'task_{hashlib.sha1(repr(sorted(done.items())).encode()).hexdigest()[:10]}.xml'
    tree.write(out)
    return out, done


def zoh(t_query, t, x):
    i = np.clip(np.searchsorted(t, t_query, side='right') - 1, 0, len(t) - 1)
    return x[i]


def check(plan_path):
    """Replay u open loop on tendon_clf's MuJoCo 4.1 plant (make() + mjtrajopt Sim) from its rest state x0.
    MJPC starts its simulation with a zero solver warm start (qacc_warmstart = 0), so the exact replay uses the same;
    mjtrajopt's Sim.initial warm start is reported too (a solver-tolerance start difference that friction amplifies)."""
    from mjtrajopt import Sim
    from planning.plan_path import tips_from_states
    from planning.spirob_mjtrajopt import make
    p = np.load(plan_path)
    system, controls, x0 = make(control_dt=float(p['control_dt']))
    assert abs(system.model.opt.timestep - 0.001) < 1e-12, system.model.opt.timestep
    U = p['u']
    with Sim(system, controls) as sim:
        _, w_init = sim.initial(x0, U[0])
        runs = {'zero warm start': sim.run(x0, U, np.zeros_like(w_init)), 'Sim.initial warm start': sim.run(x0, U, w_init)}
    q0 = x0[1:1 + system.model.nq]
    print(f'replay on tendon_clf 4.1 plant ({len(U)} ticks of {float(p["control_dt"])*1e3:.0f} ms, physics dt '
          f'{system.model.opt.timestep*1e3:.0f} ms); start qpos max diff {np.abs(q0 - p["qpos"][0]).max():.2e} rad')
    for name, tr in runs.items():
        xs = tips_from_states(system, tr.x)
        d = np.linalg.norm(xs - p['x_plan'], axis=1)
        e = np.linalg.norm(xs - p['xd'], axis=1)
        print(f'  {name:22s}: |replay - plan| mean {d.mean():.3e} m, max {d.max():.3e} m; replay vs desired mean '
              f'{1e3*e.mean():.1f} mm, max {1e3*e.max():.1f} mm')


def plan_plant(rt, rxd, out, a):
    from mjtrajopt import Sim
    from planning.plan_path import tips_from_states
    from planning.spirob_mjtrajopt import make
    dt = CONTROL_STEPS * 0.001
    system, controls, x0 = make(control_dt=dt)
    m = system.model
    assert abs(m.opt.timestep - 0.001) < 1e-12
    nq, nv = m.nq, m.nv
    n = int(round(rt[-1] / dt))
    proc = subprocess.Popen([a.bin, str(out / 'path.txt'), '--stdio', str(CONTROL_STEPS), str(a.threads), str(a.iters)],
                            cwd=Path(a.bin).parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=open(out / 'planner.log', 'w'), text=True, bufsize=1, env=env)
    t0 = time.time(); U = []
    with Sim(system, controls) as sim:
        x = x0.copy(); _, w = sim.initial(x0)
        for k in range(n):
            st = np.r_[x[0], x[1:1 + nq], x[1 + nq:1 + nq + nv]]
            proc.stdin.write(' '.join(f'{v:.17g}' for v in st) + '\n'); proc.stdin.flush()
            u = np.array(proc.stdout.readline().split(), float)
            assert u.shape == (3,), f'planner died at tick {k}'
            tr = sim.run(x, u[None], w)
            x, w = tr.x[-1].copy(), tr.warm[-1].copy()
            U.append(u)
            if k % 100 == 0:
                print(f'[{time.time()-t0:5.0f}s] t {k*dt:5.2f}  u {np.round(u, 2)}', flush=True)
        proc.stdin.close(); proc.wait()
        U = np.array(U)
        _, w0 = sim.initial(x0, U[0])
        full = sim.run(x0, U, w0)
    xs = tips_from_states(system, full.x)
    return dt, U, xs, full.x[:, 1:1 + nq], time.time() - t0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('path', nargs='?'); ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--iters', type=int, default=1); ap.add_argument('--t-end', type=float)
    ap.add_argument('--set', action='append', default=[], help='override, see task_with_overrides'); ap.add_argument('--stdio-plant', action='store_true'); ap.add_argument('--check', action='store_true'); ap.add_argument('--check-only'); ap.add_argument('--bin', default=str(BIN))
    a = ap.parse_args()
    BIN = Path(a.bin); TASK_XML = BIN.parent.parent / 'mjpc/tasks/spirob_track/task.xml'
    if not a.check_only and not BIN.exists():
        sys.exit(f'{BIN} not found: build spirob_track_plan (planning/README.md) or set MJPC_SPIROB_TRACK_BIN / --bin')
    if a.check_only:
        check(a.check_only); sys.exit()
    z = np.load(a.path, allow_pickle=True)
    rt, rxd = z['t'], z['xd']
    if a.t_end is not None:
        keep = rt <= a.t_end + 1e-9; rt, rxd = rt[keep], rxd[keep]
    out = Path(os.environ.get('RUN_DIR', '.')); out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / 'path.txt', np.c_[rt, rxd], fmt='%.7f')
    xml, settings = task_with_overrides(a.set)
    env = dict(os.environ, **({'SPIROB_TRACK_XML': str(xml)} if xml else {}))
    print('overrides:', settings or 'none (task.xml defaults)', flush=True)
    t0 = time.time()
    if a.stdio_plant:
        dt, U, xs, qpos, wall = plan_plant(rt, rxd, out, a)
        t = np.arange(len(xs)) * dt
        v = np.gradient(xs, t, axis=0); acc = np.gradient(v, t, axis=0)
        xd = zoh(t, rt, rxd)
        np.savez(out / 'plan.npz', t=t, u=U, x_plan=xs, v_plan=v, a_plan=acc, xd=xd, qpos=qpos, control_dt=dt,
                 settings=repr(settings), iters=a.iters)
        e = np.linalg.norm(xs - xd, axis=1)
        print((out / 'planner.log').read_text().strip().splitlines()[-1])
        print(f'plan {t[-1]:.2f} s in {wall:.0f} s (plant: tendon_clf MuJoCo 4.1, physics dt 1 ms): tip vs desired mean '
              f'{1e3*e.mean():.1f} mm, p95 {1e3*np.percentile(e, 95):.1f}, max {1e3*e.max():.1f}  -> {out / "plan.npz"}')
        if a.check:
            check(out / 'plan.npz')
        sys.exit()
    r = subprocess.run([a.bin, str(out / 'path.txt'), str(out / 'mjpc_plan.csv'), str(CONTROL_STEPS), str(a.threads),
                        str(a.iters)], cwd=Path(a.bin).parent, capture_output=True, text=True, env=env)
    print(r.stdout.strip())
    if r.returncode:
        print(r.stderr[-3000:]); sys.exit(r.returncode)
    d = np.genfromtxt(out / 'mjpc_plan.csv', delimiter=',', names=True)
    nq = sum(1 for n in d.dtype.names if n.startswith('q'))
    xs = np.c_[d['x'], d['y'], d['z']]
    U = np.c_[d['u0'], d['u1'], d['u2']][:-1]
    qpos = np.c_[tuple(d[f'q{i}'] for i in range(nq))]
    dt = CONTROL_STEPS * 0.001
    t = np.arange(len(xs)) * dt
    assert np.allclose(t, d['t'], atol=1e-6), 'non-uniform ticks'
    v = np.gradient(xs, t, axis=0); acc = np.gradient(v, t, axis=0)
    xd = zoh(t, rt, rxd)
    np.savez(out / 'plan.npz', t=t, u=U, x_plan=xs, v_plan=v, a_plan=acc, xd=xd, qpos=qpos, control_dt=dt,
                 settings=repr(settings), iters=a.iters)
    e = np.linalg.norm(xs - xd, axis=1)
    print(f'plan {t[-1]:.2f} s in {time.time()-t0:.0f} s: tip vs desired mean {1e3*e.mean():.1f} mm, '
          f'p95 {1e3*np.percentile(e, 95):.1f}, max {1e3*e.max():.1f}  -> {out / "plan.npz"}')
    if a.check:
        check(out / 'plan.npz')
