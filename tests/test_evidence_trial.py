"""Offline synthetic fixtures for the frozen 4h experiment."""
import json

import numpy as np
import pandas as pd
import pytest

from engine.evidence_trial import evaluate


def frame(n=100):
    return pd.DataFrame(dict(open=100., high=102., low=98., close=100., volume=100.),
                        index=pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC"))


def test_holdout_latency_exit_costs_and_mark_to_market():
    df = frame()
    df.iloc[70] = [100, 101, 97, 99, 150]
    df.iloc[71] = [110, 112, 99, 100, 100]
    df.iloc[72] = [100, 101, 79, 80, 100]
    df.iloc[78] = [120, 121, 99, 100, 100]
    df.iloc[-1] = [100, 111, 99, 110, 100]
    result = evaluate(df)
    json.dumps(result, allow_nan=False)
    assert result["coverage"]["split_index"] == 70
    assert result["coverage"]["eligible_windows"] == 22
    keep = .9985
    for key in ("baseline", "confirmed"):
        arm = result[key]
        assert arm["trade_count"] == arm["win_rate"] == 1
        assert arm["exposed_bars"] == 6
        assert arm["mean_win"] == pytest.approx(arm["net"])
        assert arm["expectancy"] == pytest.approx(arm["net"])
        assert arm["mean_loss"] is None and arm["profit_factor"] is None
        assert arm["net"] == pytest.approx(1.2 * keep**2 - 1)
        assert arm["max_drawdown"] == pytest.approx(.8 * keep - 1)
        returns = np.zeros(30)
        returns[[2, 3, 8]] = [.8 * keep - 1, .25, 1.2 * keep - 1]
        assert arm["sharpe"] == pytest.approx(
            returns.mean() / returns.std(ddof=1) * np.sqrt(2190))
    assert result["passive"]["net"] == pytest.approx(1.1 * keep**2 - 1)
    assert result["cash"]["net"] == 0
    assert result["uncertainty"]["ci95"] is None


def test_prior_only_strict_edges_and_ambiguous_sweep():
    df = frame()
    df.iloc[49, 2] = 80  # outside prior 20 for the first holdout bar
    df.iloc[70] = [100, 103, 97, 100, 200]
    df.iloc[71] = [100, 101, 96, 97, 200]  # equal close
    df.iloc[72] = [100, 101, 96, 100, 200]  # equal low
    df.iloc[73] = [100, 101, 95, 100, 172.49]  # prior mean 115
    result = evaluate(df)
    assert result["coverage"]["two_sided_excluded"] == 1
    assert result["baseline"]["signal_count"] == 1
    assert result["confirmed"]["signal_count"] == 0


def test_independent_overlap_and_incomplete_trades():
    df = frame()
    for i, low, vol in [(69, 97, 100), (70, 96, 100), (71, 95, 150),
                        (76, 94, 200), (92, 88, 200)]:
        df.iloc[i] = [100, 101, low, 100, vol]
    df.iloc[79] = [90, 101, 89, 90, 100]
    result = evaluate(df, 0)
    a, b = result["baseline"], result["confirmed"]
    assert a["signal_count"] == 4
    assert a["trade_count"] == 2 and a["skipped_overlap"] == 1
    assert b["trade_count"] == 1 and b["skipped_overlap"] == 1
    assert a["skipped_incomplete"] == b["skipped_incomplete"] == 1
    assert b["net"] == pytest.approx(-.1)
    assert a["net"] == pytest.approx(0)


def test_paired_bootstrap_reproducible_and_net_after_costs():
    df = frame(400)
    df.iloc[280, 2] = 97
    df.iloc[310] = [100, 101, 97, 100, 150]
    result = evaluate(df)
    assert result == evaluate(df)
    json.dumps(result, allow_nan=False)
    u = result["uncertainty"]
    assert u["draws"] == 2000
    assert u["net_delta"] == pytest.approx(.9985**2 - .9985**4)
    assert u["ci95"][0] == pytest.approx(0)
    assert u["ci95"][1] > u["net_delta"]
    assert result["confirmed"]["win_rate"] == 0


def test_no_valid_volume_and_short_sample():
    df = frame(30)
    df.iloc[21, 4] = np.nan
    df.iloc[22, 2] = 97
    result = evaluate(df)
    assert result["coverage"]["valid_windows"] == 0
    assert result["baseline"]["trade_count"] == 0
    assert result["confirmed"]["win_rate"] is None
    assert result["uncertainty"]["ci95"] is None
    json.dumps(result, allow_nan=False)


def test_invalid_inputs():
    df = frame()
    for bad in (df.iloc[::-1], df.drop(df.index[50]), df.iloc[:20]):
        with pytest.raises(ValueError):
            evaluate(bad)
    with pytest.raises(ValueError):
        evaluate(df, -1)
    df.iloc[70, 0] = 200
    with pytest.raises(ValueError):
        evaluate(df)
