import json
import numpy as np
import pandas as pd
import pytest
from engine import regime_trial as trial
from engine.signals import regime, regime_history


def bars():
    idx = pd.date_range('2024-01-01', periods=1000, freq='4h', tz='UTC')
    price = np.exp(np.random.default_rng(7).normal(0, .015, len(idx)).cumsum()) * 100
    return pd.DataFrame(dict(open=price, high=price*1.01, low=price*.99, close=price, volume=100.), index=idx)


def test_regimes_and_signals_ignore_future():
    data = bars()
    early = data.iloc[:900]
    pd.testing.assert_frame_equal(trial.routes(early), trial.routes(data).iloc[:900])
    assert regime(early) == regime_history(data).iloc[899].to_dict()
    assert not trial.routes(data).selected.iloc[:519].any()


@pytest.mark.parametrize("trend,volatility,expected", [
    ("uptrend","normal",[True,False]), ("range","normal",[False,True]),
    ("downtrend","normal",[False,False]), ("uptrend","high",[False,False]),
    ("range","high",[False,False])])
def test_routing(monkeypatch,trend,volatility,expected):
    data=bars()
    data.iloc[-24:]=[100,102,98,100,100]
    data.iloc[-2]=[100,104,99,103,100]
    data.iloc[-1]=[100,101,95,99,150]
    monkeypatch.setattr(trial,'regime_history',lambda df:pd.DataFrame(
        dict(trend=trend,volatility=volatility,vol_percentile=.9 if volatility=='high' else .5),index=df.index))
    assert trial.routes(data).selected.iloc[-2:].tolist()==expected


def test_holdout_and_accounting():
    data=bars()
    r=trial.evaluate(data)
    assert sum(l['bars'] for l in r['regimes'].values())==300
    assert sum(l['trades'] for l in r['regimes'].values())==r['candidate']['trade_count']
    assert r['candidate']['exposed_bars']==6*r['candidate']['trade_count']
    assert trial.evaluate(data,30)['candidate']['net']<=r['candidate']['net']
    json.dumps(r,allow_nan=False)
    with pytest.raises(ValueError):
        trial.evaluate(data.iloc[:700])
