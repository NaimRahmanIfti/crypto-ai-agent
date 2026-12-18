import pandas as pd
import pytest
from engine import data as D
from engine.backtest import BacktestConfig, backtest_positions


@pytest.mark.parametrize("symbol,kind", [("GOOGL", "s"), ("SPY", "e"), ("QQQ", "e")])
def test_stock_history_namespace_and_price_basis(monkeypatch, symbol, kind):
    def get(url, params, timeout):
        assert url.endswith(f"/{kind}/{symbol}/history")
        assert params == {"range": "5Y"}
        return {"status": 200, "data": [
            dict(t=f"2025-06-0{day}", o=10, h=12, l=9, c=11, a=8, v=40)
            for day in [4, 3, 2]]}
    monkeypatch.setattr(D, "_get", get)
    real_drop = D._drop_open_session
    monkeypatch.setattr(D, "_drop_open_session", lambda df: real_drop(df, pd.Timestamp("2025-06-04 15:00Z")))
    result = D._stockanalysis(symbol, "1d", 1)
    assert result.index.tolist() == [pd.Timestamp("2025-06-03", tz="UTC")]
    assert result.close.iloc[0] == 11


def test_daily_history_cannot_be_used_as_intraday_or_missing(monkeypatch):
    monkeypatch.setattr(D, "_get", lambda *a, **k: {"status": 200, "data": []})
    with pytest.raises(D.DataError, match="daily"):
        D._stockanalysis("GOOGL", "1m", 500)
    with pytest.raises(D.DataError, match="Incomplete"):
        D._stockanalysis("SPY", "1d", 500)


def test_replay_reports_actual_next_open_times():
    idx = pd.date_range("2026-01-01", periods=6, tz="UTC")
    pos = pd.Series([0, 1, 1, 0, 0, 0], index=idx)
    price = pd.Series([100, 101, 102, 103, 104, 105], index=idx)
    trades = backtest_positions(pos, price, BacktestConfig(target_vol=None), price)["trades"]
    assert len(trades) == 1
    assert trades[0]["entry_t"] == idx[2].timestamp() and trades[0]["entry"] == 102
    assert trades[0]["exit_t"] == idx[4].timestamp() and trades[0]["exit"] == 104
