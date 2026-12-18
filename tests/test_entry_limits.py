"""Offline paper-entry safeguards, including persisted drawdown and exit continuity."""
import json
import time

import numpy as np
import pandas as pd
import pytest

from engine.agents import config
from engine.agents.paper import PaperAgent
from engine.agents.risk import SizingAgent
from engine.costs import assumptions, entry_cost_r
from engine.risk_limits import correlated, snapshot
from tests.test_paper import signal


@pytest.fixture
def paper(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'STATE', str(tmp_path/'state'))
    monkeypatch.setattr(config, 'PATH', str(tmp_path/'risk.json'))
    return PaperAgent(quote_fn=lambda *_: dict(price=100., event_ts=time.time()),
                      bars_fn=lambda *_: None)


def close(paper, pnl, age):
    paper._save(dict(id=str(age), book='account', status='CLOSED', created=time.time()-age-1,
                     closed=time.time()-age, pnl=pnl, plan={}, reasons=[]))


def profile(scale=1.):
    prices = 100*np.exp(np.cumsum(scale*np.tile([-.04, .04], 31)))
    return snapshot(pd.Series(prices, index=pd.date_range('2026-01-01', periods=62,
                                                         freq='h', tz='UTC')), '1h', 6)


def test_volatility_caps_size_without_expanding_stop_budget(paper):
    s = signal()
    s.context['risk_snapshot'] = profile()
    SizingAgent().run([s])
    assert 0 < s.get('shares') < 11
    assert s.get('position_value') * profile()['horizon_vol'] <= 100.01
    assert 'horizon volatility' in s.provenance['shares']['source']


def test_bad_history_cannot_produce_a_volatility_estimate():
    with pytest.raises(ValueError):
        snapshot(pd.Series([100.]*60), '1h', 6)


def test_dependence_is_directional_and_unknown_counts():
    assert correlated(profile(), profile(), 'LONG', 'LONG', .75)
    assert not correlated(profile(), profile(), 'SHORT', 'LONG', .75)
    assert correlated(profile(-1), profile(), 'SHORT', 'LONG', .75)
    assert correlated(None, profile(), 'LONG', 'LONG', .75)
    assert correlated(profile(), dict(profile(), timeframe='1d'), 'LONG', 'SHORT', .75)


def test_correlated_and_pending_orders_share_cap(paper):
    config.load()
    with open(config.PATH, 'w') as output:
        json.dump({'max_correlated_exposure_pct': 15}, output)
    paper._save(dict(id='p', symbol='ALT', asset='crypto', side='LONG', book='account',
                     status='PENDING', entry_plan=100., qty=10, planned_risk=50,
                     plan={'risk_snapshot':profile()}, reasons=[]))
    check = lambda side: paper.portfolio_refusal('TEST','crypto',side,1000,profile=profile(),risk=50)
    assert 'correlated' in check('LONG')
    assert check('SHORT') is None
    assert paper.portfolio_refusal('ALT','crypto','LONG',1000,'p',profile=profile(),risk=50) is None


@pytest.mark.parametrize('pnl,age,limit', [(-260,0,'daily'),(-560,2*86400,'seven-day')])
def test_reserve_new_stop_before_hitting_loss_limit(paper, pnl, age, limit):
    close(paper,pnl,age)
    assert paper.entry_limits()['room'] == pytest.approx(40)
    paper.take([signal()])
    trade = paper._rows("symbol='TEST'")[0]
    assert trade['book'] == 'shadow' and limit in trade['note']


def test_high_water_halt_persists_when_flat(paper):
    close(paper,1000,12*86400)
    close(paper,-900,9*86400)
    assert paper.realised_pnl() == (0,0)
    assert 'drawdown' in PaperAgent().entry_limits()['paused']
    paper.take([signal()])
    assert paper._rows("symbol='TEST'")[0]['book'] == 'shadow'


def test_marked_drawdown_blocks_entries_but_exit_still_works(paper):
    paper.take([signal()])
    paper.quote_fn = lambda *_: dict(price=10.,event_ts=time.time())
    assert paper.mark_equity()['complete']
    assert paper.entry_limits()['paused']
    paper.check()
    assert paper._rows()[0]['status'] == 'CLOSED'


def test_holding_cost_and_stress_rechecked_at_fill(paper):
    s = signal()
    model = assumptions('crypto')
    model['funding_bps_per_day'] = 400
    s.context['cost_assumptions'] = model
    assert entry_cost_r(model,100,95,110,'LONG',21600,1.5) > .2
    s.set('planned_risk',64.,'test')
    paper.take([s])
    row = paper._rows()[0]
    assert row['status'] == 'CANCELLED' and 'stressed' in row['exit_reason']


def test_order_boundary_retains_submicrosecond_precision():
    from engine.agents.paper import _since
    start = 1797394880.2964401
    idx = pd.to_datetime([start-0.000001, start, start+0.000001], unit='s', utc=True)
    assert _since(pd.Series([1,2,3], index=idx), start).tolist() == [2,3]


def test_missing_pending_plan_is_cancelled(paper):
    order = dict(id='pending', setup='test', side='LONG', stop=95., target=110.,
                 qty=10., asset='crypto', book='account', planned_risk=53., status='PENDING')
    paper._open(order, 100., time.time())
    assert order['status'] == 'CANCELLED'
    assert order['exit_reason'] == 'incomplete risk plan'
