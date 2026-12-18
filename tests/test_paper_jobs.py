from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import pytest

import server
from engine.paper_jobs import Cancelled, ScanQueue, check_permission, permission


@pytest.fixture
def queue(tmp_path):
    now = [1200.]
    return ScanQueue(tmp_path / "scheduler.db", lambda: now[0]), now


def test_claim_once_across_connections(queue):
    q, now = queue
    other = ScanQueue(q.path, q.clock)
    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(q.schedule, ['alice'] * 16)) == 1
        claims = list(pool.map(lambda i: (other if i % 2 else q).claim(), range(16)))
    job, = filter(None, claims)
    assert other.start(job)
    assert not q.start(job)
    assert q.finish(job, 'done')
    assert not q.schedule('alice')
    now[0] += 60
    assert other.schedule('alice')


def test_expiry_fences_previous_worker_and_never_replays_uncertain_entries(queue):
    q, now = queue
    q.schedule('a')
    expired = q.claim()
    now[0] += 16
    job = q.claim()
    assert not q.start(expired)
    assert q.start(job)
    now[0] += 901
    assert not q.valid(job)
    assert q.claim() is None
    assert not q.finish(job, 'done')
    assert q.status('a')['status'] == 'review'
    assert not q.schedule('a')
    assert not q.acknowledge('b', job[1])
    assert q.acknowledge('a', job[1])
    assert not q.acknowledge('a', job[1])
    assert q.schedule('a')


def test_skip_stale_and_revoked(queue):
    q, now = queue
    q.schedule('a')
    now[0] += 121
    assert not q.claim()
    assert q.status('a')['status'] == 'stale'
    q.schedule('a')
    registry = Mock()
    with patch.object(server.auth, 'active_desk_keys', return_value=[]):
        assert server.process_scan(q, registry)
    registry._open.assert_not_called()
    assert q.status('a')['status'] == 'cancelled'


def test_permission_revoked_mid_scan(queue):
    q, now = queue
    q.schedule('a')
    registry = Mock()
    registry._open.return_value.paper.setting.return_value = True
    with patch.object(server.auth, 'active_desk_keys', side_effect=[['a'], ['a'], []]), \
            patch.object(server, '_scan_paper', side_effect=lambda desk: check_permission()):
        assert server.process_scan(q, registry)
    assert q.status('a')['status'] == 'cancelled'
    with pytest.raises(Cancelled), permission(lambda: False):
        pytest.fail("Revoked user entered the scan")
    check_permission()


def test_partial_failure_quarantined_per_owner(queue):
    q, now = queue
    q.schedule('a')
    q.schedule('b')
    with patch.object(server.auth, 'active_desk_keys', return_value=['a','b']), \
            patch.object(server, '_scan_paper', side_effect=[RuntimeError('partial'), None]):
        with pytest.raises(RuntimeError):
            server.process_scan(q, Mock())
        assert server.process_scan(q, Mock())
    assert q.status('a')['status'] == 'review'
    assert q.status('b')['status'] == 'done'


def test_manual_scan_loses_session_before_next_stage(tmp_path, monkeypatch):
    from engine.agents import config
    from engine.agents.orchestrator import Desk
    monkeypatch.setattr(config, "STATE", str(tmp_path))
    desk = Desk()
    submit = Mock()

    def run():
        desk._stage("Paper trader", submit)

    with patch.object(desk, "run", run):
        assert desk._claim()
        desk._job(guard=Mock(side_effect=[True, False]))
    assert not desk.state["running"]
    assert "expired" in desk.state["error"]
    submit.assert_not_called()
