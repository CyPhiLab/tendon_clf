"""simulate_model's per-step qpos log (used to render runs afterwards) and the logs kept by a stopped run."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import utils  # noqa: E402


@pytest.fixture(autouse=True)
def repo_cwd(monkeypatch):
    monkeypatch.chdir(ROOT)  # Robot resolves mujoco_models/ against the working directory


def run(**kw):
    return utils.simulate_model(headless=True, control_scheme='id_clf_qp', experiment='set', model_name='tendon',
                                target_pos='pos1', sim_duration=0.5, **kw)


def test_qpos_logged_every_step():
    logs = run(log_qpos=True)
    dt = np.diff(logs['qpos_time'])
    assert logs['qpos'].shape == (len(logs['qpos_time']), 4)
    assert np.allclose(dt, dt[0]) and dt[0] > 0
    assert logs['qpos_time'][-1] == pytest.approx(logs['sim_time'][-1], abs=5 * dt[0])
    assert np.ptp(logs['qpos'], axis=0).max() > 0


def test_no_qpos_by_default():
    assert 'qpos' not in run()


def test_failed_controller_keeps_logs(monkeypatch):
    calls = {'n': 0}
    real = utils.IDCLFQPController.__call__

    def failing(self, *args, **kwargs):
        calls['n'] += 1
        if calls['n'] > 30:
            raise ValueError('solver failed')
        return real(self, *args, **kwargs)

    monkeypatch.setattr(utils.IDCLFQPController, '__call__', failing)
    with pytest.raises(utils.SimulationDiverged) as info:
        run(log_qpos=True)
    error = info.value
    assert isinstance(error, RuntimeError) and 'solver failed' in str(error)
    assert len(error.logs['qpos']) == 30 and error.time > 0
    assert isinstance(error.__cause__, ValueError)
