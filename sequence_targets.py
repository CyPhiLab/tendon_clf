"""Shared ordered set-point sequences for MuJoCo experiments."""

import numpy as np


SEQUENCE_HOLD_SECONDS = 10.0

# Clockwise ordering for the four set points on each robot's test loop.
SEQUENCE_TARGETS = {
    "helix": np.array([
        [0.25, 0.05, 0.50],
        [0.30, 0.00, 0.55],
        [0.25, -0.05, 0.50],
        [0.20, 0.00, 0.45],
        [0.25, 0.05, 0.50],
    ]),
    "spirob_horz": np.array([
        [0.00, 0.250, 0.125],
        [0.05, 0.225, 0.150],
        [0.00, 0.200, 0.175],
        [-0.05, 0.225, 0.150],
        [0.00, 0.250, 0.125],
    ]),
    "tendon": np.array([
        [0.15, 0.00, 0.25],
        [0.20, 0.00, 0.15],
        [0.15, 0.00, 0.05],
        [0.10, 0.00, 0.15],
        [0.15, 0.00, 0.25],
    ]),
    # helix9 (the helix on its 9 Bowden cables): a 4 cm circle tilted like helix's, centred 6.4 cm above the tip at
    # rest (0, 0, 0.256), among helix9/suite.py's robot-generated reachable targets.
    "helix9": np.array([
        [0.00, 0.04, 0.32],
        [0.04, 0.00, 0.35],
        [0.00, -0.04, 0.32],
        [-0.04, 0.00, 0.29],
        [0.00, 0.04, 0.32],
    ]),
    # MyoHand index fingertip: a 3 cm circle in the y-z plane around the fingertip of MyoSuite's mid-range pose
    # (myoHandReachRandom's IF box centre), 9.5 cm from the settled start; every point is reachable by joint-limited IK.
    "myohand": np.array([
        [-0.151, -0.547, 1.485],
        [-0.151, -0.517, 1.455],
        [-0.151, -0.547, 1.425],
        [-0.151, -0.577, 1.455],
        [-0.151, -0.547, 1.485],
    ]),
    # Points of utils' myofinger circle (y-z plane at x = 0.22), clockwise as
    # seen from behind the hand (looking along +x, +y on the left).
    "myofinger": np.array([
        [0.22, 0.03, 0.20],
        [0.22, 0.00, 0.23],
        [0.22, -0.03, 0.20],
        [0.22, 0.00, 0.17],
        [0.22, 0.03, 0.20],
    ]),
}
