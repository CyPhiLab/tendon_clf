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
    # Five-fingertip MyoHand (Robot('myohand5')): each set point is a whole-hand posture, the five tips (thumb, index,
    # middle, ring, little) of the hand settled 4 s under a constant muscle activation from the settled start, so the
    # five tips are reachable together, muscles and contacts included (~/scratch/tendon_clf/myohand/targets5.json,
    # reference postures 2, 4, 7, 5, held out from the five-tip gain tuning). Moves: 81 mm (mean over tips) from the
    # settled start to P2, then 205, 168, 108, 61 mm. Every task-space controller stalls about 9 mm (P7) and 12 mm (P5)
    # short on the last two, with one tip 24-33 mm off: no controller has a posture term (checked 2026-12-23).
    "myohand5": np.array([
        [[-0.12756, -0.46679, 1.31284], [-0.10939, -0.55049, 1.30760], [-0.12307, -0.55550, 1.29353], [-0.13886, -0.54419, 1.28863], [-0.15843, -0.53063, 1.28918]],  # P2
        [[-0.20989, -0.55319, 1.38526], [-0.21092, -0.50509, 1.44375], [-0.27160, -0.57690, 1.48655], [-0.29869, -0.54670, 1.48326], [-0.29481, -0.54249, 1.45546]],  # P4
        [[-0.12780, -0.49825, 1.36085], [-0.14222, -0.46105, 1.41768], [-0.09631, -0.58165, 1.37511], [-0.10828, -0.56778, 1.35527], [-0.11460, -0.54335, 1.34386]],  # P7
        [[-0.19177, -0.43108, 1.29078], [-0.15365, -0.46762, 1.34638], [-0.15023, -0.54153, 1.26215], [-0.17155, -0.53887, 1.26718], [-0.19791, -0.52530, 1.27426]],  # P5
        [[-0.12756, -0.46679, 1.31284], [-0.10939, -0.55049, 1.30760], [-0.12307, -0.55550, 1.29353], [-0.13886, -0.54419, 1.28863], [-0.15843, -0.53063, 1.28918]],  # P2
    ]),
}
