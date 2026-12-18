import json
from pathlib import Path

import pytest

from engine import forward_worker as worker
from scripts.forward_service import definition


@pytest.fixture
def desk(tmp_path, monkeypatch):
    monkeypatch.setattr(worker.config, 'STATE', str(tmp_path))
    monkeypatch.setattr(worker.data, 'DEMO', False)
    now = [1800000100.]
    monkeypatch.setattr(worker.time, 'time', lambda: now[0])
    return now


def test_missing_ledger_blocks_and_never_registers(desk):
    assert worker.health()['status'] == 'missing'
    with pytest.raises(RuntimeError):
        worker.cycle()
    assert worker.health()['status'] == 'blocked'
    assert not Path(worker.config.state_path('validation.db')).exists()


def test_changed_rules_block_before_network(desk, monkeypatch):
    worker.collector.register()
    assert worker.preflight()
    monkeypatch.setattr(worker.collector, 'POLICY', 'changed')
    monkeypatch.setattr(worker.collector, 'collect', lambda: pytest.fail('unexpected request'))
    with pytest.raises(RuntimeError):
        worker.cycle()
    assert not worker.health()['healthy']


def test_duplicate_lock_and_exception_recovery(desk):
    with pytest.raises(ValueError):
        with worker.exclusive():
            with pytest.raises(RuntimeError):
                with worker.exclusive():
                    pytest.fail('second collector entered')
            raise ValueError('crash')
    with worker.exclusive():
        pass


def test_restart_and_late_exit_preserve_evidence(desk, monkeypatch):
    c = worker.collector
    c.register()
    monkeypatch.setattr(c, 'inputs', lambda symbol: dict(
        factors={'trend': .3}, regime='uptrend', available_at=desk[0], history_hash='test',
        bar_close=int(desk[0]//c.BAR)*c.BAR))
    monkeypatch.setattr(c, 'quote', lambda symbol, t: (100., t, dict(source='fixture', received_at=t)))
    worker.cycle()
    assert worker.health()['healthy']
    desk[0] += 121
    assert worker.health()['status'] == 'stale'
    worker.cycle()
    assert all(r['recorded_pairs'] == 1 for r in worker.health()['symbols'].values())
    desk[0] += 10*c.BAR+301
    worker.cycle()
    for trial in worker.validation.forward_report()['strategies']:
        assert trial['decisions'] == trial['excluded'] == 1
        assert not trial['resolved'] and not trial['coverage_thresholds_met']


def test_provider_error_and_subsequent_recovery(desk, monkeypatch):
    worker.collector.register()
    monkeypatch.setattr(worker.collector, 'collect', lambda: [
        dict(symbol='BTC', error='secret provider message'), dict(symbol='ETH')])
    worker.cycle()
    assert worker.health()['status'] == 'collection_error'
    assert 'secret' not in json.dumps(worker.health())
    monkeypatch.setattr(worker.collector, 'collect', lambda: [dict(symbol=x) for x in ('BTC','ETH')])
    worker.cycle()
    assert worker.health()['healthy']


def test_corrupt_and_future_health_fail_closed(desk):
    path = Path(worker.config.state_path('forward-health.json'))
    path.write_text('{')
    assert worker.health()['status'] == 'invalid'
    worker._publish(dict(status='healthy', checked=desk[0]+1, symbols={}))
    assert not worker.health()['healthy']


def test_launch_agent_is_single_cycle_without_trading():
    spec = definition()
    assert spec['RunAtLoad'] and spec['StartInterval'] < worker.MAX_AGE
    assert spec['EnvironmentVariables']['QUANT_PAPER_AUTOSTART'] == '0'
    assert spec['ProgramArguments'][-1].endswith('scripts/collect_forward.py')
    assert len(spec['ProgramArguments']) == 2
