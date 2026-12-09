# Planning benchmark: tracking planned trajectories on SpiRob

Offline planners turn desired tip paths into **dynamically feasible** trajectories on the exact simulated plant, and
the controllers are scored on how well they track them. This tests the controllers on motions the robot can actually
do. A hand-made path is often not feasible: the tendon map is strongly history dependent, see [Background](#background).

## Setup

```bash
uv sync          # Python 3.12; mjtrajopt is pinned to a commit of the private CyPhiLab/mjtrajopt repo (SSH access needed)
```

MJPC is only needed to make new MJPC plans; the committed plans and all tracking work without it. It lives in
`CyPhiLab/mujoco_mpc_cyphilab`, branch `spirob-track` (MuJoCo 4.1, task `SpiRob Track`). Build instructions are in
`mjpc/tasks/spirob_track/README.md` on that branch. Point `MJPC_SPIROB_TRACK_BIN` at the built `spirob_track_plan`
(default `~/projects/mujoco_mpc_cyphilab/build/bin/spirob_track_plan`).

## Pipeline

All commands run from the repo root. On zach-home, put long runs through the queue
(`job --name X -- uv run python -u ...`).

| Step | Command | Output |
|---|---|---|
| 1. Desired paths | `uv run python planning/gen_paths.py` (tuning) and `--heldout` | `results/planning/paths/{tuning,heldout}/*.npz` |
| 2a. mjtrajopt plan | `uv run python -u planning/plan_path.py results/planning/paths/tuning/wp0.npz` | `$RUN_DIR/plan.npz` (about 17 min) |
| 2b. MJPC plan | `uv run python -u planning/plan_mjpc.py results/planning/paths/tuning/wp0.npz --check` | `$RUN_DIR/plan.npz` (about 5 min) |
| 3. Track one plan | `uv run python -u planning/track_plan.py PLAN.npz [variants]` | scores + traces |
| 4. Whole benchmark | `uv run python -u planning/benchmark.py --sweep` | `$RUN_DIR/<set>/<planner>/<path>/results.json` (about 3–4 h) |
| 4b. MJPC tracker | `uv run python -u planning/mjpc_track.py` | adds "MJPC tracker" to each results.json (about 1.2 h) |
| 5. Tables | `uv run python planning/summarize.py RUN_DIR --md OUT.md` | markdown tables |

The 30 plans used for the results are committed in `results/planning/plans/{tuning,heldout}/{mjtrajopt,mjpc}/`.
Step 1 reproduces the committed desired paths exactly. Plans are not bit-reproducible: CEM and predictive sampling are
seeded but depend on thread scheduling.

**Desired paths**, each 22–26 s from the rest pose: random waypoint sequences (5 goals, 3–19 cm apart, drawn from
robot-generated tip positions in `results/refpaths/`, minimum-jerk legs at 8 cm/s, 3 s holds), task-space shapes
(circle, figure-eight, line) and the paper's set points P1–P4.
- **Tuning set:** wp0–wp2, circle, fig8, line, paper.
- **Held-out set:** wp3–wp8, plus a smaller circle and a larger figure-eight at another centre (`circle_h`, `fig8_h`),
  never used for any choice.

**Planners**
- **mjtrajopt** (`plan_path.py`): offline receding-window CEM. 2 s windows, keeping 1 s of each; knots every 0.2 s;
  64 samples × 12 iterations. Uses `spirob_mjtrajopt.py`, which is bit-identical to `robot.Robot`'s simulation.
- **MJPC** (`plan_mjpc.py`): predictive sampling with a 1 s horizon and 32 samples. MJPC's own simulation replays
  bit-identically on tendon_clf's plant, except for rare sub-mm rounding differences after contact; `--check` reports it.

**Metric:** mean distance between the tracked tip and the **planned** tip path (mm), in tracking mode (the controller
gets the plan's position, velocity and acceleration). Also reported: error against the desired path, tip-acceleration
RMS (smoothness) and set-point holds.

**Baselines:** IC, UIC, IC-QP and CLF-QP at their default gains, and at gains chosen on the tuning set from a 12-point
sweep (Kp × {0.25, 0.5, 1, 2} with Kd = 2√Kp, then Kd × {1, 2, 4}).

## Results

`results/planning/RESULTS.md` holds the tables from the committed run (`results/planning/tracking/`). Summary of the
held-out set (16 plans):

| Controller | Avg distance from plan | Worst plan |
|---|---|---|
| MJPC tracker (not real time: 0.15×, perfect model, 0.5 s preview) | 3.9 mm | 7 mm |
| **ID-CLF-QP, beta 50 (new default)** | **10.8 mm** | 27 mm |
| ID-CLF-QP, beta 200 (previous default) | 18.7 mm | 36 mm |
| IC-QP, tuned gains (best baseline) | 27.2 mm | 103 mm |
| CLF-QP, default / tuned | 35.7 / 38.0 mm | 137 / 125 mm |
| IC, default / tuned | 73.5 / 79.6 mm | 157 / 166 mm |
| UIC, default / tuned | 85.4 / 82.2 mm | 153 / 156 mm |
| IC-QP, default | 120.4 mm | 267 mm |

- **ID-CLF-QP beats every real-time baseline on both planners' plans**, about 2.5× better on average than the best
  tuned baseline, and far better in the worst case.
- **MJPC as a tracker** (`mjpc_track.py`) is about 3× more accurate than ID-CLF-QP (3.9 vs 10.8 mm held out), but it
  runs at about 0.15× real time with a perfect model and preview, and has brief 15–50 mm excursions on every plan. It
  is an upper reference for what model-based optimization achieves on these plans, not a real-time alternative. On
  hardware its perfect-model advantage would shrink.
- **Beta 50 nearly halves the error of the previous default (200).** That is why `robot.py`'s SpiRob default changed
  on 2026-12-08. **The paper's SpiRob set-point and sequence results used beta 200 and need rerunning.**
- **Baseline tuning transfers unevenly.** It helps IC-QP a lot (120 → 27 mm); IC, UIC and CLF-QP do about the same or
  worse on held-out paths with their tuning-set gains. IC-QP's and UIC's best configs sit at the Kd × 4 edge of the
  sweep, so a wider sweep may improve them a little.
- **CLF-QP is fine on some paths but breaks down on others** (wp7, the held-out shapes: 27–137 mm).

## Background

- **History dependence** (`hysteresis.py`): the same constant tensions settle the tip up to about 300 mm apart
  depending on what came before. Relaxing is a slow creep (1–4 mm/s), caused by tendon frictionloss and damping against
  very soft distal springs. So there is no global map from tensions to tip position, and feasibility depends on the
  current state. Hence planners that roll out the full plant.
- **Snap-through:** some plans (mjtrajopt wp1 at about 12.3 s) jump the tip about 12 cm in 0.3 s through a curl. A
  tip-only controller doesn't trigger it and stays on the other branch of shapes (`shape_check.py` shows a 24°
  joint-RMS shape difference). This is the largest single error source for ID-CLF-QP on the tuning set.
- **Explored and not kept on this branch** (code archived on zach-home in
  `~/archive/tendon_clf-planning-experiments-2026-12/`):
  - Plan feedforward (pull toward the plan's tensions) and a joint-space shape term toward the plan's configuration.
    Together they fixed the snap-through (wp1: 44 → 7 mm) but gained under 1 mm on average on held-out plans.
  - A model-consistent target acceleration, constraint-force prediction, full ID and soft unactuated rows: no benefit,
    and the last two made tracking worse.

## Files

| File | What |
|---|---|
| `spirob_mjtrajopt.py` | mjtrajopt adapter: tendon_clf's SpiRob plant, with Robot's python-side model edits |
| `gen_paths.py` | desired paths |
| `plan_path.py` / `plan_mjpc.py` | the two planners (MJPC needs the external binary) |
| `track_plan.py` | tracking harness: controller variants, modes, scores, traces |
| `metrics.py` | scoring |
| `benchmark.py` / `summarize.py` | run everything / tables |
| `mjpc_track.py` | MJPC as a tracking baseline (needs the MJPC binary); merges into the benchmark's results |
| `hysteresis.py`, `shape_check.py` | diagnostics: history dependence, shape drift |
| `render_plans.py`, `render_tracking.py` | videos of the plans / of controllers tracking a plan (MUJOCO_GL=egl) |
| `../tools/refpaths.py` | robot-generated reference paths (`results/refpaths/`, source of reachable waypoints) |
| `../tools/sampled_setpoints.py` | constant-input settle simulator (`Sim`), used by the above |

## Open next steps

1. Rerun the paper's SpiRob set-point and sequence experiments with beta 50.
2. Robustness: model mismatch, sensor noise and delay. All results so far are nominal with perfect state.
3. A wider gain sweep for IC-QP (Kd × 8) so the strongest baseline isn't limited by the sweep range.
4. Optionally give IC-QP and CLF-QP plan feedforward too, for a fully matched-information comparison.
