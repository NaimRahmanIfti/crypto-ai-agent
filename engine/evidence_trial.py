"""Frozen historical trial. Call separately for BTC and ETH on closed 4h OHLCV.

All rates are fractions. Signals must originate in the holdout. Earlier rows
only supply trailing references. No fetching, fitting, or order submission.
"""
import numpy as np
import pandas as pd


_LOOKBACK = 20
_DELAY = 2  # Signal at t close, skip t+1, enter t+2 open.
_HOLD = 6
_BLOCK = 12
_DRAWS = 2000
_SEED = 42


def _metrics(factors, trades, exposed):
    equity = np.r_[1., factors.cumprod()]
    returns = factors - 1
    sd = returns.std(ddof=1) if len(returns) > 1 else 0.
    trade_returns = np.asarray(trades) - 1
    gains = trade_returns[trade_returns > 0]
    losses = trade_returns[trade_returns < 0]
    return dict(
        mean_win=float(gains.mean()) if gains.size else None,
        mean_loss=float(losses.mean()) if losses.size else None,
        expectancy=float(trade_returns.mean()) if trades else None,
        profit_factor=float(gains.sum() / -losses.sum()) if losses.size else None,
        net=float(equity[-1] - 1),
        max_drawdown=float((equity / np.maximum.accumulate(equity) - 1).min()),
        sharpe=float(returns.mean() / sd * np.sqrt(365 * 6)) if sd else None,
        trade_count=len(trades),
        win_rate=float(np.mean(np.asarray(trades) > 1)) if trades else None,
        exposed_bars=exposed,
    )


def _arm(bars, signals, keep, *, fills=None, hold=_HOLD):
    opens = bars.open.to_numpy()
    closes = bars.close.to_numpy()
    factors = np.ones(len(bars))
    trades = []
    busy_until = skipped = incomplete = 0
    for signal in np.flatnonzero(signals):
        entry = int(signal) + _DELAY
        exit_at = entry + hold
        if exit_at >= len(bars):
            incomplete += 1
            continue
        if entry < busy_until:
            skipped += 1
            continue
        # Mark every held close. The exit gap and fee belong to the exit
        # bar, which may also contain the next non-overlapping entry.
        marks = np.r_[opens[entry], closes[entry:exit_at], opens[exit_at]]
        moves = marks[1:] / marks[:-1]
        moves[[0, -1]] *= keep
        factors[entry:exit_at + 1] *= moves
        trades.append(opens[exit_at] / opens[entry] * keep**2)
        if fills is not None:
            fills.append((int(signal), entry, exit_at, float(trades[-1] - 1)))
        busy_until = exit_at
    stats = _metrics(factors, trades, len(trades) * hold)
    stats.update(signal_count=int(signals.sum()), skipped_overlap=skipped,
                 skipped_incomplete=incomplete)
    return stats, factors


def _paired(base, confirmed, delta):
    """Resample the same circular blocks of bar returns, including flat time."""
    n = len(base)
    result = dict(method="paired circular block bootstrap", block_bars=_BLOCK,
                  seed=_SEED, draws=0, net_delta=delta, ci95=None)
    if n < 2 * _BLOCK or not np.any(base != confirmed):
        result["reason"] = "Too few blocks or identical return paths"
        return result
    # Prefix sums allow exact-length draws without materializing every bar.
    logs = np.log(np.column_stack((base, confirmed)))
    prefix = np.vstack((np.zeros(2), np.vstack((logs, logs[:_BLOCK])).cumsum(axis=0)))
    rng = np.random.default_rng(_SEED)
    lengths = np.minimum(_BLOCK, n - np.arange(0, n, _BLOCK))
    differences = []
    for offset in range(0, _DRAWS, 100):
        start = rng.integers(n, size=(min(100, _DRAWS - offset), len(lengths)))
        totals = (prefix[start + lengths] - prefix[start]).sum(axis=1)
        a, b = np.expm1(totals).T
        differences.extend(b - a)
    result.update(draws=_DRAWS, ci95=np.quantile(differences, [.025, .975]).tolist())
    return result


def evaluate(df, cost_bps=15):
    """Compare volume-confirmed minus baseline on one chronological asset.

    Require consecutive closed 4h bars. Deduct proportional cost per side.
    Passive buys the first holdout open and sells the last holdout close.
    Undefined Sharpe, win rate and unsupported intervals are JSON null.
    """
    cost_bps = float(cost_bps)
    if not 0 <= cost_bps < 10000:
        raise ValueError("cost_bps must be in [0, 10000)")
    cols = ["open", "high", "low", "close", "volume"]
    if not set(cols).issubset(df.columns) or len(df) < _LOOKBACK + 1:
        raise ValueError("Need at least 21 OHLCV bars")
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex) or not (
            (idx[1:] - idx[:-1]) == pd.Timedelta(hours=4)).all():
        raise ValueError("Expected consecutive chronological 4h timestamps")
    data = df[cols].astype(float)
    prices = data[cols[:4]]
    if (not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any().any()
            or (prices.max(axis=1) > data.high).any()
            or (prices.min(axis=1) < data.low).any()):
        raise ValueError("Invalid OHLC prices")

    split = len(data) * 7 // 10
    bars = data.iloc[split:]
    n = len(bars)
    keep = 1 - cost_bps / 10000
    valid, below, above, reclaim, confirmed = reclaim_signals(data)
    reclaim, confirmed = reclaim.iloc[split:], confirmed.iloc[split:]
    baseline, a = _arm(bars, reclaim, keep)
    filtered, b = _arm(bars, confirmed, keep)

    marks = np.r_[bars.open.iloc[0], bars.close.to_numpy()]
    passive = marks[1:] / marks[:-1]
    passive[0] *= keep
    passive[-1] *= keep
    coverage = dict(total_bars=len(data), split_index=split, holdout_bars=n,
                    start=idx[split].isoformat(), end=idx[-1].isoformat(),
                    valid_windows=int(valid.iloc[split:].sum()),
                    eligible_windows=int(valid.iloc[split:-(_DELAY + _HOLD)].sum()),
                    two_sided_excluded=int((valid & below & above).iloc[split:].sum()))
    return dict(
        settings=dict(interval="4h", lookback=_LOOKBACK, holdout_fraction=.3,
                      relative_volume_min=1.5, extra_latency_bars=1,
                      holding_bars=_HOLD, cost_bps_per_side=cost_bps),
        coverage=coverage, baseline=baseline, confirmed=filtered,
        passive=_metrics(passive, [marks[-1] / marks[0] * keep**2], n),
        cash=_metrics(np.ones(n), [], 0),
        uncertainty=_paired(a, b, filtered["net"] - baseline["net"]),
    )


def reclaim_signals(data):
    """Shared control signals. Windows exclude the decision bar."""
    prior = data.shift(1).rolling(_LOOKBACK)
    low, high = prior.low.min(), prior.high.max()
    below = (data.low < low) & (data.close > low)
    above = (data.high > high) & (data.close < high)
    # Match LiquidityVolumeAgent's validity gate for both arms.
    volume = data.volume.where(np.isfinite(data.volume) & (data.volume >= 0))
    mean = volume.shift(1).rolling(_LOOKBACK).mean()
    valid = volume.notna() & (mean > 0)
    reclaim = valid & below & ~above
    confirmed = reclaim & (volume / mean >= 1.5)
    return valid, below, above, reclaim, confirmed
