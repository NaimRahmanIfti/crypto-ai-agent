import sqlite3
from contextlib import closing

import pytest

from scripts import forward_handoff as handoff

worker = handoff.worker
collector = handoff.collector


@pytest.fixture
def desk(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    source.mkdir()
    monkeypatch.setenv('QUANT_FORWARD_DIR', str(source))
    monkeypatch.setattr(worker.config, 'STATE', str(tmp_path / 'unused'))
    monkeypatch.setattr(worker.data, 'DEMO', False)
    now = [1800000100.]
    monkeypatch.setattr(worker.time, 'time', lambda: now[0])
    monkeypatch.setattr(collector, 'inputs', lambda symbol: dict(
        factors={'trend': .3}, regime='uptrend', available_at=now[0], history_hash='test',
        bar_close=int(now[0]//collector.BAR)*collector.BAR))
    monkeypatch.setattr(collector, 'quote', lambda symbol, t: (100., t, dict(source='fixture', received_at=t)))
    collector.register()
    (source / 'accounts.db').write_text('private-account')
    return source, tmp_path / 'snapshot.db', now


@pytest.mark.parametrize('elapsed', [0, 144001, 144301])
def test_transfer(desk, monkeypatch, elapsed):
    source, snapshot, now = desk
    worker.cycle()
    now[0] += elapsed
    worker.cycle()
    report = handoff.export(snapshot)
    assert report['pairs'] == 2 and report['pending_pairs'] == (2 if not elapsed else 0)
    assert snapshot.stat().st_mode & 0o777 == 0o600
    assert b'private-account' not in snapshot.read_bytes()
    target = source.parent / 'volume'
    target.mkdir()
    monkeypatch.setenv('QUANT_FORWARD_DIR', str(target))
    sha = report['sha256']
    assert handoff.verify(snapshot, sha) == report
    assert handoff.restore(snapshot, sha) == report
    assert {p.name for p in target.iterdir()} == {'validation.db', 'forward.lock'}
    assert worker.health()['status'] == 'missing'
    assert handoff.verify(target / 'validation.db', sha) == report
    with pytest.raises(ValueError):
        handoff.restore(snapshot, sha)


def test_exclusion_and_paths(desk, monkeypatch):
    source, snapshot, _ = desk
    with worker.exclusive(), pytest.raises(RuntimeError):
        handoff.export(snapshot)
    snapshot.symlink_to(source / 'accounts.db')
    with pytest.raises(ValueError):
        handoff.export(snapshot)
    assert snapshot.read_text() == 'private-account'
    snapshot.unlink()
    monkeypatch.setattr(collector, 'POLICY', 'changed')
    with pytest.raises(ValueError):
        handoff.export(snapshot)
    assert not snapshot.exists()


@pytest.mark.parametrize('damage', [
    'DROP TRIGGER immutable_decisions_UPDATE',
    'CREATE TABLE accounts(secret TEXT)',
    'INSERT INTO decisions SELECT "fake",strategy_id,"fake",created,snapshot FROM decisions LIMIT 1',
])
def test_damage(desk, damage):
    source, snapshot, _ = desk
    worker.cycle()
    with closing(sqlite3.connect(source / 'validation.db')) as db:
        db.executescript(damage)
    with pytest.raises(ValueError):
        handoff.export(snapshot)
    assert not snapshot.exists()


def test_copy_damage(desk, monkeypatch):
    source, snapshot, _ = desk
    sha = handoff.export(snapshot)['sha256']
    target = source.parent / 'volume'
    target.mkdir()
    monkeypatch.setenv('QUANT_FORWARD_DIR', str(target))
    with worker.exclusive(), pytest.raises(RuntimeError):
        handoff.restore(snapshot, sha)
    monkeypatch.setattr(handoff.shutil, 'copyfile', lambda src, dst: dst.write_bytes(b'broken'))
    with pytest.raises(ValueError):
        handoff.restore(snapshot, sha)
    assert not (target / 'validation.db').exists()
    snapshot.chmod(0o644)
    with pytest.raises(ValueError):
        handoff.verify(snapshot, sha)
    snapshot.chmod(0o600)
    snapshot.write_bytes(snapshot.read_bytes() + b'changed')
    with pytest.raises(ValueError):
        handoff.verify(snapshot, sha)


def test_committed_wal_only(desk):
    source, snapshot, _ = desk
    with closing(sqlite3.connect(source / 'validation.db')) as db:
        assert db.execute('PRAGMA journal_mode=WAL').fetchone() == ('wal',)
        worker.cycle()
        db.execute('BEGIN IMMEDIATE')
        db.execute('CREATE TABLE uncommitted(secret TEXT)')
        assert handoff.export(snapshot)['pending_pairs'] == 2
        db.rollback()
    assert not snapshot.with_name(snapshot.name + '-wal').exists()


def test_missing_or_truncated_source(desk):
    source, snapshot, _ = desk
    ledger = source / 'validation.db'
    ledger.unlink()
    with pytest.raises(FileNotFoundError):
        handoff.export(snapshot)
    assert not ledger.exists()
    ledger.write_bytes(b'broken')
    with pytest.raises(sqlite3.DatabaseError):
        handoff.export(snapshot)
    assert not snapshot.exists()
