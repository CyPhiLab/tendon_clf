"""Run the planning benchmark: track every committed plan (results/planning/plans/<set>/<planner>/<path>.npz) with the
controller variants and write OUT/<set>/<planner>/<path>/results.json (+ traces). Then summarize with summarize.py.

  --sweep   also run each baseline's 12-point gain grid (Kp x {0.25,0.5,1,2}, Kd x {1,2,4}), which summarize.py uses
            to choose baseline gains on the tuning set
  --sets / --planners / --paths   restrict the run (e.g. a quick check on one plan)

Each plan runs its variants in parallel (--workers); plans run one after another. Only results.json and log.txt are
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
from planning.track_plan import BASELINES, DEFAULT_VARIANTS  # noqa: E402

GRID = [f'{b} Kp{s:g} Kd{k:g}' for b in BASELINES for s in (0.25, 0.5, 1, 2) for k in (1, 2, 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.environ.get('RUN_DIR', str(ROOT / 'results' / 'planning' / 'tracking')))
    ap.add_argument('--sweep', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--sets', nargs='*', default=['tuning', 'heldout'])
    ap.add_argument('--planners', nargs='*', default=['mjtrajopt', 'mjpc'])
    ap.add_argument('--paths', nargs='*', default=None)
    ap.add_argument('--traces', action='store_true', help='keep per-run traces (large: about 240 MB for a full --sweep run)')
    ap.add_argument('--log-qpos', action='store_true')
    a = ap.parse_args()
    variants = DEFAULT_VARIANTS + ([v for v in GRID if v not in DEFAULT_VARIANTS] if a.sweep else [])
    plans = sorted((ROOT / 'results' / 'planning' / 'plans').glob('*/*/*.npz'))
    plans = [p for p in plans if p.parts[-3] in a.sets and p.parts[-2] in a.planners and (a.paths is None or p.stem in a.paths)]
    print(f'{len(plans)} plans x {len(variants)} variants -> {a.out}', flush=True)
    for n, plan in enumerate(plans, 1):
        out = Path(a.out) / plan.parts[-3] / plan.parts[-2] / plan.stem
        out.mkdir(parents=True, exist_ok=True)
        print(f'[{n}/{len(plans)}] {plan.relative_to(ROOT)}', flush=True)
        cmd = [sys.executable, '-u', str(ROOT / 'planning' / 'track_plan.py'), str(plan), *variants,
               '--workers', str(a.workers), '--out', str(out)] + (['--log-qpos'] if a.log_qpos else []) + ([] if (a.traces or a.log_qpos) else ['--no-trace'])
        with open(out / 'log.txt', 'w') as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)


if __name__ == '__main__':
    main()
