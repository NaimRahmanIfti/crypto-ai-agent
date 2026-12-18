import json

import pytest

from engine import forward_collector as c
from engine import validation as v


@pytest.fixture
def clock(tmp_path, monkeypatch):
    monkeypatch.setattr(v.config, 'STATE', str(tmp_path))
    monkeypatch.setattr(c.data, 'DEMO', False)
    now = [1800000100.]
    monkeypatch.setattr(c.time, 'time', lambda: now[0])
    monkeypatch.setattr(c, 'inputs', lambda s: dict(
        factors={'trend': .45, 'momentum': -.28125}, history_hash='data', regime='mixed',
        bar_close=int(now[0]//c.BAR)*c.BAR, available_at=now[0]))
    monkeypatch.setattr(c, 'quote', lambda s, t: (
        100 if now[0] == 1800000100 else 110, now[0], dict(source='fixture',received_at=now[0])))
    c.register()
    return now


def btc():
    return [s for s in v.forward_report()['strategies'] if s['spec']['name'].startswith('BTC')]


def test_pair_is_idempotent_and_resolves_at_same_quote(clock):
    c.register()
    c.tick('BTC')
    c.tick('BTC')
    assert len(btc()) == 2 and all(s['pending'] == 1 for s in btc())
    clock[0] += 10*c.BAR
    assert c.tick('BTC')['last_outcome'] == 'resolved'
    c.tick('BTC')
    with v._db() as db:
        returns = sorted(json.loads(r[0])['net_return'] for r in db.execute('SELECT snapshot FROM outcomes'))
    assert returns == pytest.approx([0, .10-.0015*2.1])
    assert sum(r['paired'] for r in v.forward_report()['comparisons']) == 1
    assert all(not s['promotion_allowed'] for s in btc())


def test_atomic_entry_and_exit(clock, monkeypatch):
    def interrupt(name):
        orig = getattr(v, name)
        def write(*args):
            result = orig(*args)
            if args[0].total_changes == 2:
                raise RuntimeError('interrupted')
            return result
        monkeypatch.setattr(v, name, write)
    original = v._record_decision
    interrupt('_record_decision')
    with pytest.raises(RuntimeError):
        c.tick('BTC')
    assert all(s['decisions'] == 0 for s in btc())
    monkeypatch.setattr(v, '_record_decision', original)
    c.tick('BTC')
    clock[0] += 10*c.BAR
    interrupt('_resolve_decision')
    with pytest.raises(RuntimeError):
        c.tick('BTC')
    assert all(s['pending'] == 1 for s in btc())


def test_no_backfill_and_missed_windows(clock):
    c.tick('BTC')
    clock[0] += c.PERIOD + c.WINDOW + 1
    assert c.tick('BTC')['last_outcome'] == 'excluded'
    assert all(s['excluded'] == 1 and s['missed_windows'] == 1 for s in btc())
    clock[0] += c.PERIOD - c.WINDOW
    c.tick('BTC')
    assert all(s['pending'] == 1 and s['missed_windows'] == 1 for s in btc())


def test_stale_or_pre_input_trade_cannot_enter(clock, monkeypatch):
    clock[0] += 2
    monkeypatch.setattr(c, 'quote', lambda s,t:(100,t-1,{}))
    with pytest.raises(ValueError, match='precedes'):
        c.tick('BTC')
    assert all(s['decisions'] == 0 for s in btc())


def test_demo_disabled(clock, monkeypatch):
    monkeypatch.setattr(c.data,'DEMO',True)
    with pytest.raises(ValueError):
        c.register()
    with pytest.raises(ValueError):
        c.tick('ETH')
