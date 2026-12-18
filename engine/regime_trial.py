"""Offline regime allocation diagnostic. No order or signal routing."""
import numpy as np
import pandas as pd

from .signals import regime_history
from .evidence_trial import _arm, _paired, evaluate as reference, reclaim_signals
from .exposure_control import matched_control


def routes(df):
    state = regime_history(df)
    valid, _, _, _, confirmed = reclaim_signals(df)
    high = df.high.shift().rolling(20).max()
    breakout = valid & (df.close > high)
    # Require a complete 500-observation volatility reference after warm-up.
    ready = np.arange(len(df)) >= 519
    lane = np.select(
        [~ready | state.vol_percentile.isna(), state.volatility.eq('high'),
         state.trend.eq('downtrend'), state.trend.eq('uptrend')],
        ['warmup', 'high_volatility', 'downtrend', 'uptrend'], default='mixed')
    selected = ((lane == 'uptrend') & breakout) | ((lane == 'mixed') & confirmed)
    return pd.DataFrame(dict(lane=lane, selected=selected, confirmed=confirmed,
                             ungated=breakout | confirmed), index=df.index)


def evaluate(df, cost_bps=15):
    if len(df) < 750:
        raise ValueError('Need a full volatility reference before the holdout')
    ref = reference(df, cost_bps)
    split = ref['coverage']['split_index']
    bars = df.iloc[split:]
    choices = routes(df).iloc[split:]
    keep = 1 - cost_bps / 10000
    fills = []
    candidate, path = _arm(bars, choices.selected, keep, fills=fills)
    comparisons = {}
    for name in ['confirmed', 'ungated']:
        metrics, control = _arm(bars, choices[name], keep)
        comparisons[name] = dict(metrics=metrics, difference=_paired(
            control, path, candidate['net'] - metrics['net']))
    lanes = {}
    for name in ['uptrend', 'mixed', 'downtrend', 'high_volatility']:
        mask = choices.lane.eq(name)
        realized = [ret for i, _, _, ret in fills if mask.iloc[i]]
        lanes[name] = dict(bars=int(mask.sum()), signals=int((choices.selected & mask).sum()),
                           trades=len(realized), expectancy=float(np.mean(realized)) if realized else None)
    return dict(coverage=ref['coverage'], cost_bps=cost_bps, candidate=candidate,
                comparison=comparisons, regimes=lanes, passive=ref['passive'], cash=ref['cash'],
                matched=matched_control(bars, len(fills), cost_bps, candidate['net']))
