"""Where the benchmark's files live per robot. SpiRob (the original study) keeps results/planning/; other robots get
results/planning/<robot>/. Each has paths/{tuning,heldout}/, plans/{tuning,heldout}/<planner>/ and tracking/."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROBOTS = ('spirob_horz', 'tendon', 'helix', 'myofinger', 'helix9', 'myohand', 'myohand5')


def robot_dir(robot='spirob_horz'):
    return ROOT / 'results' / 'planning' if robot == 'spirob_horz' else ROOT / 'results' / 'planning' / robot
