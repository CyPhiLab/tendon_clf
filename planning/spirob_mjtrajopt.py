"""SpiRob shortcut for planning/robot_mjtrajopt.py (kept for existing imports): the mjtrajopt plant of
tendon_clf's spirob_horz, bit-identical to robot.Robot's simulation.

    from planning.spirob_mjtrajopt import make
    system, controls, x0 = make(control_dt=0.02)
"""
from planning import robot_mjtrajopt as _R

ROBOT = 'spirob_horz'
TIP = _R.TIP


def _robot(control_scheme='id_clf_qp'):
    return _R.robot_instance(ROBOT, control_scheme)


def make(control_dt=0.02, robot=None):
    return _R.make(ROBOT, control_dt=control_dt, robot=robot)


def check_equivalence(seconds=4.0, seed=0):
    return _R.check_equivalence(ROBOT, seconds=seconds, seed=seed)
