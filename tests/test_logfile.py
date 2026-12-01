"""Compressed recordings: writing, reading, truncated files, run names."""

import gzip
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spirob_zmq.common import TRACKING_STATE  # noqa: E402
from spirob_zmq.ekf_report import export_tracking_csv  # noqa: E402
from spirob_zmq.logfile import find_logs, open_log, read_lines, run_name  # noqa: E402


def records(n):
    return [json.dumps({'t': float(i), 'topic': '/x', 'msg': {'i': i}}) + '\n' for i in range(n)]


@pytest.mark.parametrize('name', ['run.jsonl', 'run.jsonl.gz'])
def test_round_trip(tmp_path, name):
    path = tmp_path / name
    with open_log(path, 'w') as f:
        f.writelines(records(5))
    assert list(read_lines(path)) == records(5)
    with open(path, 'rb') as f:
        assert (f.read(2) == b'\x1f\x8b') == name.endswith('.gz')


def test_truncated_gzip_reads_up_to_the_break(tmp_path, capsys):
    path = tmp_path / 'killed.jsonl.gz'
    with open_log(path, 'w') as f:
        f.writelines(records(1000))
        f.flush()  # sync point, as the recorder does every second
        f.writelines(records(10))
    data = path.read_bytes()
    path.write_bytes(data[:-20])  # drop the end marker and some of the last block
    lines = list(read_lines(path))
    assert lines[:1000] == records(1000)
    assert all(line.endswith('\n') for line in lines)
    for line in lines:
        json.loads(line)
    assert 'ends early' in capsys.readouterr().err


def test_run_name_and_find_logs(tmp_path):
    assert run_name('a/20261113_221605.jsonl.gz') == '20261113_221605'
    assert run_name('a/20261113_221605.jsonl') == '20261113_221605'
    (tmp_path / 'sp').mkdir()
    for name in ['a.jsonl', 'b.jsonl.gz', 'b.jsonl', 'notes.txt']:
        (tmp_path / 'sp' / name).write_text('')
    assert [p.name for p in find_logs(tmp_path, '*/*')] == ['a.jsonl', 'b.jsonl.gz']


def test_report_names_outputs_after_the_run(tmp_path):
    path = tmp_path / '20261113_221605.jsonl.gz'
    msg = {'stamp': 1.0, 'site_name': 's', 'source': 'vicon', 'frame': 'mujoco', 'is_valid': True,
           'position_m': [0.0, 0.2, 0.1], 'target_m': [0.0, 0.2, 0.1], 'error_m': [0, 0, 0], 'error_norm_m': 0.0}
    with gzip.open(path, 'wt') as f:
        f.write(json.dumps({'t': 1.0, 'topic': TRACKING_STATE, 'msg': msg}) + '\n')
    assert export_tracking_csv(path) == tmp_path / '20261113_221605_tracking.csv'


@pytest.mark.skipif(sys.platform == 'win32', reason='uses SIGINT')
def test_recorder_writes_complete_gzip(tmp_path):
    """topic record on a .gz path, stopped the way launch.py stops it, leaves a valid gzip file."""
    zmq = pytest.importorskip('zmq')
    from spirob_zmq.core import encode
    pub_addr, sub_addr = 'tcp://127.0.0.1:57655', 'tcp://127.0.0.1:57656'  # away from a running system
    env = dict(os.environ, PYTHONPATH=str(ROOT), SPIROB_ZMQ_PUB=pub_addr, SPIROB_ZMQ_SUB=sub_addr)
    broker = subprocess.Popen([sys.executable, '-m', 'spirob_zmq.broker'], cwd=ROOT, env=env)
    path = tmp_path / 'rec.jsonl.gz'
    rec = subprocess.Popen([sys.executable, '-m', 'spirob_zmq.topic', 'record', str(path)], cwd=ROOT, env=env)
    try:
        pub = zmq.Context.instance().socket(zmq.PUB)
        pub.connect(pub_addr)
        time.sleep(1.0)  # let both subscriptions settle
        for i in range(50):
            pub.send_multipart(encode('/spirob/test', {'i': i}))
            time.sleep(0.01)
        time.sleep(0.3)
        rec.send_signal(signal.SIGINT)
        assert rec.wait(timeout=5) == 0
    finally:
        for proc in (rec, broker):
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    with gzip.open(path, 'rt') as f:  # raises if the end marker is missing
        got = [json.loads(line) for line in f]
    assert [r['msg']['i'] for r in got if r['topic'] == '/spirob/test'] == list(range(50))
