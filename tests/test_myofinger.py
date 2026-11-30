"""MyoSuite muscle finger (myofinger): model, muscle input matrix, activation inversion, control."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robot import Robot  # noqa: E402


@pytest.fixture(autouse=True)
def repo_cwd(monkeypatch):
    # Robot resolves mujoco_models/ against the working directory.
    monkeypatch.chdir(ROOT)


def random_state(robot, rng):
    m, d = robot.model, robot.data
    d.qpos[:] = rng.uniform(m.jnt_range[:, 0], m.jnt_range[:, 1])
    d.qvel[:] = rng.normal(scale=0.5, size=m.nv)
    d.act[:] = rng.uniform(0.0, 1.0, size=m.na)
    mujoco.mj_forward(m, d)


def test_model_layout():
    robot = Robot('myofinger', 'id_clf_qp')
    m = robot.model
    assert (m.nq, m.nv, m.nu, m.na) == (4, 4, 5, 5)
    assert np.all(m.actuator_dyntype == mujoco.mjtDyn.mjDYN_MUSCLE)
    assert robot.task_site_name == 'IFtip'
    assert m.body('target').mocapid[0] >= 0
    np.testing.assert_array_equal(robot.get_control_bounds()[0] >= 0.0, True)
    # Over-actuated: every inverse-dynamics row is actuated.
    assert robot.n_act == m.nv
    np.testing.assert_array_equal(robot.T, np.eye(m.nv))


def test_muscle_input_matrix_reconstructs_actuator_force():
    robot = Robot('myofinger', 'id_clf_qp')
    rng = np.random.default_rng(0)
    for _ in range(20):
        random_state(robot, rng)
        robot.update_input_matrix()
        np.testing.assert_allclose(
            robot.B @ robot.data.act + robot.actuator_bias_torque,
            robot.data.qfrc_actuator, atol=1e-8, rtol=1e-10)


def test_inverse_dynamics_residual_vanishes():
    # M qacc + h = B act, with h carrying gravity/Coriolis, joint passive, constraint and
    # passive muscle forces (robot.get_passive_forces).
    robot = Robot('myofinger', 'id_clf_qp')
    rng = np.random.default_rng(1)
    for _ in range(20):
        random_state(robot, rng)
        robot.update_input_matrix()
        h = robot.get_bias_forces() + robot.get_passive_forces()
        residual = robot.get_mass_matrix() @ robot.data.qacc + h - robot.B @ robot.data.act
        assert np.abs(residual).max() < 1e-6 * max(1.0, np.abs(robot.data.qfrc_actuator).max())


def test_activation_inversion_reaches_target_in_one_step():
    robot = Robot('myofinger', 'id_clf_qp')
    rng = np.random.default_rng(2)
    for _ in range(20):
        random_state(robot, rng)
        lb, ub = robot.activation_bounds()
        assert np.all(lb <= robot.data.act + 1e-12) and np.all(robot.data.act <= ub + 1e-12)
        target = rng.uniform(lb, ub)
        robot.apply_control_input(target)
        mujoco.mj_step(robot.model, robot.data)
        np.testing.assert_allclose(robot.data.act, target, atol=1e-10)


def test_activation_bounds_are_the_one_step_extremes():
    robot = Robot('myofinger', 'id_clf_qp')
    rng = np.random.default_rng(3)
    random_state(robot, rng)
    act0 = robot.data.act.copy()
    lb, ub = robot.activation_bounds()
    for ctrl, expected in ((0.0, lb), (1.0, ub)):
        robot.data.act[:] = act0
        robot.data.ctrl[:] = ctrl
        mujoco.mj_step(robot.model, robot.data)
        np.testing.assert_allclose(robot.data.act, expected, atol=1e-12)


@pytest.mark.parametrize('model_name', ['tendon', 'helix'])
def test_underactuated_robots_keep_their_basis(model_name):
    robot = Robot(model_name, 'id_clf_qp')
    assert robot.n_act == robot.nu < robot.model.nv
    T_expected, _ = robot.complete_basis(robot.B.T)
    np.testing.assert_allclose(robot.T, T_expected)
    np.testing.assert_array_equal(robot.actuator_bias_torque, 0.0)


def test_id_clf_qp_reaches_a_set_point():
    from utils import set_target, simulate_model
    logs = simulate_model(headless=True, control_scheme='id_clf_qp', target_pos='pos1',
                          experiment='set', model_name='myofinger', sim_duration=2.0)
    err = np.linalg.norm(logs['x'] - logs['xd'], axis=1)
    np.testing.assert_allclose(logs['xd'][-1], set_target('pos1', 'myofinger'))
    assert err[0] > 0.02
    assert err[-1] < 2e-3
    assert np.all(logs['u'] >= 0.0) and np.all(logs['u'] <= 1.0)
