"""Run the planning benchmark: track every committed plan (<robot dir>/plans/<set>/<planner>/<path>.npz) with the
controller variants and write OUT/<set>/<planner>/<path>/results.json (+ traces). Then summarize with summarize.py.

  --sweep   also run each baseline's 15-point gain grid (Kp x {0.25,0.5,1,2,4}, Kd x {1,2,4}; helix9 and MyoHand: Kd x
            {0.5,1,2} around their set-point-tuned gains) and ID-CLF-QP's beta grid (BETA_GRID; not for SpiRob, helix9 or
            MyoHand, whose settings are robot.py's), which summarize.py uses to choose them on the tuning set
  --robot   spirob_horz (default), tendon, helix, myofinger, helix9 or myohand; plans and results under planning/layout.py's robot dir
  --variants V [V ...] --merge   run just these variants and add them to existing results.json files (e.g. the
            ID-CLF-QP gain grid at the chosen beta: --ours-gains 25)
  --ours-gains BETA   ID-CLF-QP's gain grid (same 15 points as the baselines') at beta = BETA
  --sets / --planners / --paths   restrict the run (e.g. a quick check on one plan)

Each plan runs its variants in parallel (--workers, default 14); plans run one after another. Runs that stay more than
25 cm off the reference for 1 s are stopped early and scored as failed (--abort, --no-abort to disable; the committed
SpiRob results were made without it). Only results.json and log.txt are
written unless --traces. The committed results/planning/tracking/ is the output of a full --sweep run. Full run with --sweep: 30 plans x
50 variants, about 3-4 h on 8 workers.

Usage (repo root): uv run python -u planning/benchmark.py [--out DIR] [--sweep] [--workers 8] [--sets tuning heldout]
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from planning.layout import robot_dir  # noqa: E402
from planning.track_plan import BASELINES, BETA_GRID, default_variants  # noqa: E402

GAIN_GRID = [(s, k) for s in (0.25, 0.5, 1, 2, 4) for k in (1, 2, 4)]
# helix9 / MyoHand (robot_mjtrajopt.DEMO_ROBOTS): around the baselines' set-point-tuned gains, which already carry their
# own damping factor (track_plan.py), so Kd is scaled down as well as up.
DEMO_GAIN_GRID = [(s, k) for s in (0.25, 0.5, 1, 2, 4) for k in (0.5, 1, 2)]


def grid(robot):
    from planning.robot_mjtrajopt import DEMO_ROBOTS
    g = DEMO_GAIN_GRID if robot in DEMO_ROBOTS else GAIN_GRID
    return [f'{b} Kp{s:g} Kd{k:g}' for b in BASELINES for s, k in g]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--robot', default='spirob_horz')
    ap.add_argument('--out', default=None, help="default: $RUN_DIR, else <robot dir>/tracking")
    ap.add_argument('--sweep', action='store_true')
    ap.add_argument('--workers', type=int, default=14, help='parallel runs per plan (16-thread machine; ~0.3 GB each)')
    ap.add_argument('--abort', type=float, nargs=2, default=[0.25, 1.0], metavar=('DIST_M', 'TIME_S'),
                    help='early stop: a run more than DIST_M off for TIME_S is cut and scored as failed (default 0.25 m, 1 s)')
    ap.add_argument('--no-abort', action='store_true', help='run every simulation to the end (as for the SpiRob results)')
    ap.add_argument('--robust', default=None, help='robustness condition (planning/robustness.py)')
    ap.add_argument('--sets', nargs='*', default=['tuning', 'heldout'])
    ap.add_argument('--planners', nargs='*', default=['mjtrajopt', 'mjpc'])
    ap.add_argument('--paths', nargs='*', default=None)
    ap.add_argument('--traces', action='store_true', help='keep per-run traces (large: about 240 MB for a full --sweep run)')
    ap.add_argument('--log-qpos', action='store_true')
    ap.add_argument('--variants', nargs='*', default=None)
    ap.add_argument('--ours-gains', type=float, default=None)
    ap.add_argument('--merge', action='store_true')
    a = ap.parse_args()
    a.out = a.out or os.environ.get('RUN_DIR', str(robot_dir(a.robot) / 'tracking'))
    base = default_variants(a.robot)
    from planning.robot_mjtrajopt import DEMO_ROBOTS
    beta_sweep = a.robot not in ('spirob_horz',) + DEMO_ROBOTS     # ours keeps robot.py's settings on the paper's robots
    extra = (grid(a.robot) + ([f'ID-CLF-QP beta{b:g}' for b in BETA_GRID] if beta_sweep else [])) if a.sweep else []
    variants = base + [v for v in extra if v not in base]
    if a.variants or a.ours_gains is not None:
        variants = list(a.variants or []) + ([f'ID-CLF-QP beta{a.ours_gains:g} Kp{s:g} Kd{k:g}' for s, k in GAIN_GRID]
                                            if a.ours_gains is not None else [])
    plans = sorted((robot_dir(a.robot) / 'plans').glob('*/*/*.npz'))
    plans = [p for p in plans if p.parts[-3] in a.sets and p.parts[-2] in a.planners and (a.paths is None or p.stem in a.paths)]
    print(f'{len(plans)} plans x {len(variants)} variants -> {a.out}', flush=True)
    for n, plan in enumerate(plans, 1):
        out = Path(a.out) / plan.parts[-3] / plan.parts[-2] / plan.stem
        out.mkdir(parents=True, exist_ok=True)
        print(f'[{n}/{len(plans)}] {plan.relative_to(ROOT)}', flush=True)
        cmd = [sys.executable, '-u', str(ROOT / 'planning' / 'track_plan.py'), str(plan), *variants,
               '--workers', str(a.workers), '--out', str(out)] + (['--log-qpos'] if a.log_qpos else []) + ([] if (a.traces or a.log_qpos) else ['--no-trace']) + (['--merge'] if a.merge else []) + ([] if a.no_abort else ['--abort', str(a.abort[0]), str(a.abort[1])]) + (['--robust', a.robust] if a.robust else [])
        with open(out / ('log_merge.txt' if a.merge else 'log.txt'), 'a' if a.merge else 'w') as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)


if __name__ == '__main__':
    main()
