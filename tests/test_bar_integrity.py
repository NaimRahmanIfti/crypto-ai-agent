"""No market access. Exchange calendar and provider adapters use frozen inputs."""
from collections import OrderedDict
from unittest.mock import Mock

import pandas as pd
import pytest

from engine import data as D, feeds, pipeline, sessions
from engine.bar_integrity import contiguous_history

BTC = D.Instrument("BTC", "crypto", "1m")
NOW = pd.Timestamp("2026-11-27 18:00:20Z").timestamp()


def candles(idx):
    return pd.DataFrame(dict(open=100.,high=102.,low=98.,close=101.,volume=20.), index=idx)


@pytest.fixture
def history():
    return candles(pd.date_range(end="2026-11-27 17:59Z", periods=351, freq="min"))


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(D, 'DEMO', False)
    monkeypatch.setattr(D, 'CACHE_DIR', str(tmp_path))
    monkeypatch.setattr(D.time, 'time', lambda: NOW)
    for label in ('_failures','_rest_quote_memo','_rest_quote_errors'):
        monkeypatch.setattr(D, label, OrderedDict())
    monkeypatch.setattr(feeds, 'HUB', feeds.FeedHub(':memory:', clock=lambda: NOW))


def test_crypto_gaps_and_duplicates(history):
    assert len(contiguous_history(pd.concat([history, history.tail(1)]),BTC,NOW)) == 351
    with pytest.raises(D.DataError, match='Conflicting'):
        contiguous_history(pd.concat([history, history.tail(1).assign(volume=8)]),BTC,NOW)
    with pytest.raises(D.DataError, match='contiguous'):
        contiguous_history(history.drop(history.index[-2]),BTC,NOW)
    trimmed = contiguous_history(history.drop(history.index[10]),BTC,NOW)
    assert len(trimmed) == 340
    for frame in [history.iloc[:-1],history.shift(1,freq="min")]:
        with pytest.raises(D.DataError, match='Latest'):
            contiguous_history(frame,BTC,NOW)


def test_stock_thanksgiving_short_session_and_weekend():
    cal = sessions.nyse()
    schedule = cal.schedule.loc['2026-11-01':'2026-11-27']
    idx = pd.DatetimeIndex([t for r in schedule.itertuples() for t in
                            pd.date_range(r.open, r.close, freq="15min", inclusive="left")])
    df = candles(idx)
    inst = D.Instrument("AAPL","stock","15m")
    assert idx[-1] == pd.Timestamp("2026-11-27 17:45Z")
    assert len(contiguous_history(df, inst, NOW+86400)) == len(idx)
    with pytest.raises(D.DataError,match="contiguous"):
        contiguous_history(df.drop(idx[-15]),inst,NOW)
    with pytest.raises(D.DataError):
        contiguous_history(df,inst,NOW-30)


def test_failover_cache_expiry_and_negative_cache(history,isolated,monkeypatch):
    first = Mock(return_value=history.iloc[:-1])
    second = Mock(return_value=history)
    monkeypatch.setitem(D.PROVIDERS, "crypto", [("lagging",first),("current",second)])
    assert D.load(BTC)[1] == "current"
    assert D.load(BTC)[1] == "current"
    assert second.call_count == 1
    monkeypatch.setattr(D.time, "time", lambda: NOW+60)
    for _ in range(2):
        with pytest.raises(D.DataError,match="Latest"):
            D.load(BTC)
    assert first.call_count == second.call_count == 2


def test_stale_binance_switches_to_coinbase(isolated,monkeypatch):
    old = dict(lastPrice='100',priceChangePercent='1',quoteVolume='20',closeTime=(NOW-200)*1000)
    current = dict(price='99',bid='98',ask='101',time='2026-11-27T18:00:14Z')
    get = Mock(side_effect=[old,old,current])
    monkeypatch.setattr(D,'_get',get)
    assert D.quote(BTC)['source'] == 'coinbase'
    assert D.quote(BTC)['price'] == 99
    assert get.call_count == 3


def test_reconcile_before_other_venue(isolated,monkeypatch):
    hub = feeds.HUB
    hub.state("coinbase-stream",connected=True,last_message=NOW)
    hub.publish('crypto','BTC',dict(source='coinbase-stream',event_ts=NOW-5,price=105,reconcile_required=True))
    get = Mock(return_value=dict(price='105',bid='103',ask='107',time='2026-11-27T18:00:16Z'))
    monkeypatch.setattr(D,'_get',get)
    assert D.quote(BTC)['source'] == 'coinbase'
    assert D.quote(BTC)['transport'] == 'websocket'
    assert get.call_count == 1


def test_reject_crossed_or_unverified():
    for fields in [dict(bid=3,ask=2),dict(reconcile_required=True),dict(stale=True),dict(verified=False)]:
        assert not D.quote_is_fresh(dict(price=2,event_ts=NOW,**fields),'crypto',20,NOW)


def test_analysis_expires_at_new_minute(isolated,monkeypatch):
    compute = Mock(return_value={})
    monkeypatch.setattr(pipeline,'_analysis_work',pipeline.WorkCache())
    monkeypatch.setattr(pipeline,'_analyze',compute)
    pipeline.analyze('BTC','crypto','1m')
    pipeline.analyze('BTC','crypto','1m')
    monkeypatch.setattr(D.time,'time',lambda:NOW+40)
    pipeline.analyze('BTC','crypto','1m')
    assert compute.call_count == 2


def test_expiry_moves_over_short_day_and_weekend():
    assert sessions.next_bar_close("stock","1h",pd.Timestamp("2026-11-27 17:30Z").timestamp()) == pd.Timestamp("2026-11-30 15:30Z").timestamp()
    assert sessions.next_bar_close("stock","1d",pd.Timestamp("2026-11-27 00:00Z").timestamp()) == pd.Timestamp("2026-11-30 21:00Z").timestamp()
    assert sessions.next_bar_close("crypto","1m",NOW-80) == NOW+40
