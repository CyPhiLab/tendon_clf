"""Ablation of ID-CLF-QP on the planning benchmark: every committed plan tracked by ours with one ingredient changed.

Variants: ours (robot.py defaults, beta 50), no-clf (CLF row removed, robot.use_clf = False), full-id (all inverse-
dynamics rows hard), beta0, beta200 (the previous default), no-u (input penalty w3 -> 1e-9). Same trial and metric as planning/track_plan.py (tracking
mode). Writes OUT/results.jsonl, one line per plan x variant.

helix9 and myohand5 (--robot): their 15 direct references (results/planning/<robot>/plans/*/direct), run in their demo
loops like planning/benchmark.py (early stop 25 cm off for 1 s); written to results/planning/<robot>/ablation/.

Usage (repo root): uv run python -u planning/ablate.py [--robot spirob_horz] [--out DIR] [--paths wp3 ...] [--workers 8]
Then: uv run python tools/tracking_tables.py
"""
import argparse
import json
import sys
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import robot as robot_mod  # noqa: E402
import utils  # noqa: E402
from planning import track_plan  # noqa: E402

VARIANTS = {'ours': 'ID-CLF-QP', 'no-clf': 'ID-CLF-QP', 'full-id': 'ID-CLF-QP', 'beta0': 'ID-CLF-QP beta0',
            'beta200': 'ID-CLF-QP beta200', 'no-u': 'ID-CLF-QP',
            'with-u': 'ID-CLF-QP'}
_SIM = utils.simulate_model
_INIT = robot_mod.Robot.__init__
_FLAGS = {}


def _init(self, *a, **k):
    _INIT(self, *a, **k)
    self.use_clf = _FLAGS.get('use_clf', True)
    if _FLAGS.get('no_u') and self.control_scheme == 'id_clf_qp':
        self.reg_u = 1e-9
    if _FLAGS.get('with_u') and self.control_scheme == 'id_clf_qp':
        self.reg_u = getattr(self, 'reg_u_tuned', self.reg_u)  # the earlier tuned w3 (robot.py, 2026-12-19)


# Installed once at import: track_plan.trial wraps Robot.__init__ on its first call in each process and relies on
# that wrapper staying in place, so it must not be replaced per trial.
robot_mod.Robot.__init__ = _init


def trial(args):
    name, plan, out, robot = args
    _FLAGS['use_clf'] = name != 'no-clf'
    _FLAGS['no_u'] = name == 'no-u'
    _FLAGS['with_u'] = name == 'with-u'
    utils.simulate_model = (lambda *a, **k: _SIM(*a, **dict(k, full_id=True))) if name == 'full-id' else _SIM
    from planning.robot_mjtrajopt import DEMO_ROBOTS
    if robot in DEMO_ROBOTS:   # demo loop: full ID by the variant token; use_clf / with_u via the Robot hook above
        v = 'ID-CLF-QP fullid' if name == 'full-id' else VARIANTS[name]
        res = track_plan.trial((v, 'track', str(plan), out, False, False, robot, {}, (0.25, 1.0)))
    else:
        res = track_plan.trial((VARIANTS[name], 'track', str(plan), out, False, False))
    p = Path(plan)
    row = dict(variant=name, set=p.parts[-3], planner=p.parts[-2], path=p.stem,
               **{k: v for k, v in res.items() if isinstance(v, (int, float, str))})
    with open(Path(out) / 'results.jsonl', 'a') as f:
        f.write(json.dumps(row) + '\n')
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--robot', default='spirob_horz')
    ap.add_argument('--out', default=None, help='default: results/planning/ablation (SpiRob), else <robot dir>/ablation')
    ap.add_argument('--paths', nargs='*')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--variants', nargs='*', default=list(VARIANTS), choices=list(VARIANTS))
    a = ap.parse_args()
    from planning.layout import robot_dir
    a.out = a.out or str(robot_dir(a.robot) / 'ablation')
    Path(a.out).mkdir(parents=True, exist_ok=True)
    plans = sorted((robot_dir(a.robot) / 'plans').glob('*/*/*.npz'))
    if a.robot != 'spirob_horz':
        plans = [p for p in plans if p.parts[-2] == 'direct']
    plans = [p for p in plans if a.paths is None or p.stem in a.paths]
    jobs = [(v, p, a.out, a.robot) for p in plans for v in a.variants]
    print(f'{len(plans)} plans x {len(a.variants)} variants -> {a.out}', flush=True)
    with get_context('fork').Pool(a.workers, maxtasksperchild=10) as pool:
        for i, r in enumerate(pool.imap_unordered(trial, jobs), 1):
            print(f'{i}/{len(jobs)} {r["set"]}/{r["planner"]}/{r["path"]} {r["variant"]}: '
                  f'{1e3 * r["plan_mean"]:.1f} mm {r.get("stop", "")}', flush=True)


if __name__ == '__main__':
    main()
