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
