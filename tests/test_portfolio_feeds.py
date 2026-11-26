"""Regression coverage for accounting and feed failure boundaries; no network."""
import sqlite3
import time
from datetime import datetime, timezone
from unittest.mock import patch

import pytest
from engine.agents import config
from engine.agents.paper import PaperAgent
from engine.costs import assumptions, holding_cost, side_rate, trade_cost
from engine.feeds import FeedHub
from engine.performance import equity_metrics


def test_frozen_costs_and_short_borrow():
    model = assumptions('stock', {'paper_costs': {'stock': {'borrow_apr_pct': 36.5, 'funding_bps_per_day': 2}}})
    assert side_rate(model) == .0005
    assert holding_cost(model, 1000, 'SHORT', 86400) == pytest.approx(1.2)
    assert holding_cost(model, 1000, 'LONG', 86400) == pytest.approx(.2)
    t = dict(asset='stock', setup='trend', side='SHORT', qty=10, fill=100, opened=100, plan={'cost_assumptions': model})
    assert trade_cost(t, 90, 86500)['total'] == pytest.approx(2.15)
    assert assumptions('stock', plan={'cost_per_side': .002})['fee_bps'] == 20


def test_equity_marks_are_immutable_and_not_backfilled(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'STATE', str(tmp_path/'state'))
    monkeypatch.setattr(config, 'PATH', str(tmp_path/'risk.json'))
    p = PaperAgent()
    first = p.mark_equity(now=120)
    assert first['complete'] and first['equity'] == config.load()['budget']
    assert p.mark_equity(now=125) == first
    p.mark_equity(now=240)
    stats = p.portfolio_stats()
    assert stats['total_marks'] == 2
    assert stats['evaluated_segment_marks'] == 1
    assert stats['metrics']['sharpe'] is None
    with pytest.raises(sqlite3.IntegrityError):
        p._db().execute('DELETE FROM equity_marks')
    p._db().rollback()


def test_equity_statistics_refuse_gaps_and_capital_changes():
    marks = [dict(t=i*60, equity=e, capital=100, complete=True) for i,e in enumerate([100,90,95,110])]
    result = equity_metrics(marks, min_returns=2, min_span_days=0)
    assert result['max_drawdown'] == pytest.approx(.1)
    assert result['sharpe'] is not None
    assert equity_metrics(marks)['sharpe'] is None
    marks[-1]['t'] += 60
    assert equity_metrics(marks, min_returns=2, min_span_days=0)['sharpe'] is None
    marks[-1]['capital'] = 200
    assert 'Capital changed' in equity_metrics(marks)['note']


def test_stream_gap_disconnect_staleness_and_venue_reconciliation(tmp_path):
    now = [1000.]
    hub = FeedHub(tmp_path/'feed.db', clock=lambda:now[0])
    hub.state('coinbase-stream', connected=True, last_message=1000)
    def event(trade_id, at=1000):
        return dict(type='ticker', product_id='BTC-USD', trade_id=trade_id,
                    time=datetime.fromtimestamp(at, timezone.utc).isoformat(),
                    price='100', best_bid='99', best_ask='101')
    hub.coinbase(event(1))
    assert hub.quote('crypto','BTC')['price'] == 100
    hub.coinbase(event(1))
    assert hub.trade_ids['BTC-USD'] == 1
    hub.coinbase(event(3))
    assert hub.quote('crypto','BTC') is None
    hub.reconciled('crypto','BTC', {'source':'binance','event_ts':1000})
    assert hub.quote('crypto','BTC') is None
    hub.reconciled('crypto','BTC', {'source':'coinbase','event_ts':1000})
    assert hub.quote('crypto','BTC') is not None
    hub.state('coinbase-stream', connected=False)
    assert hub.quote('crypto','BTC') is None
    hub.state('coinbase-stream', connected=True)
    now[0] += 16
    assert hub.quote('crypto','BTC') is None
    assert not hub.publish('crypto','BTC', {'price':100,'event_ts':2000,'source':'coinbase-stream'})
    assert not hub.publish('crypto','BTC', {'price':float('nan'),'event_ts':1016,'source':'coinbase-stream'})
