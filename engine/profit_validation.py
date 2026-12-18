"""Offline, long/cash research. No trading or strategy updates."""
import math
import numpy as np
from .validation import block_uncertainty


def net(r, bps):
    if not math.isfinite(r) or r <= -1 or not math.isfinite(bps) or bps < 0:
        raise ValueError('Invalid modeled return or cost')
    return r - bps / 10000 * (2 + r)


def matched(values, active, regimes, seed=9137, draws=5000):
    """Randomize timing, conditioning on the exact trade count within each regime."""
    rng = np.random.default_rng(seed)
    totals = np.zeros(draws)
    for label in sorted(set(regimes)):
        pos = np.flatnonzero(np.array(regimes) == label)
        count = int(active[pos].sum())
        if count:
            shuffled = rng.permuted(np.broadcast_to(values[pos], (draws,len(pos))), axis=1)
            totals += shuffled[:, :count].sum(axis=1)
    totals /= len(values)
    return dict(median=float(np.median(totals)), low=float(np.quantile(totals,.025)),
                high=float(np.quantile(totals,.975)), draws=draws)


def metrics(series, active):
    bets = series[active]
    wins, losses = bets[bets>0], bets[bets<0]
    equity = np.cumprod(np.r_[1., 1.+series])
    return dict(trades=len(bets), opportunities=len(series),
                win_rate=float(np.mean(bets>0)) if len(bets) else None,
                avg_win=float(wins.mean()) if wins.size else None,
                avg_loss=float(losses.mean()) if losses.size else None,
                profit_factor=float(wins.sum()/-losses.sum()) if losses.size else None,
                expectancy=float(bets.mean()) if len(bets) else None,
                mean=float(series.mean()), compounded=float(equity[-1]-1),
                exit_drawdown=float((equity/np.maximum.accumulate(equity)-1).min()))


def compare(rows, bps, horizon, seed=9137, draws=5000):
    if not rows:
        return None
    if any(a['time'] >= b['time'] or a['exit_time'] > b['time'] for a,b in zip(rows,rows[1:])):
        raise ValueError('Overlapping or unordered opportunities')
    if any(not x['time'] < x['exit_time'] for x in rows):
        raise ValueError('Invalid chronology')
    values = np.array([net(x['return'],bps) for x in rows])
    regimes = [x['regime'] for x in rows]
    result, series = {}, {}
    for label in ('fixed','proposed'):
        if label not in rows[0]:
            continue
        mask = np.array([x[label] for x in rows],dtype=bool)
        series[label] = v = values*mask
        groups = {}
        for regime in sorted(set(regimes)):
            idx = np.array(regimes)==regime
            groups[regime] = metrics(v[idx],mask[idx])
        result[label] = dict(**metrics(v,mask), regimes=groups,
                             matched=matched(values,mask,regimes,seed,draws))
    if 'proposed' in series:
        diff = series['proposed'] - series['fixed']
        result['changed'] = sum(x['proposed'] != x['fixed'] for x in rows)
        result['delta'] = block_uncertainty([(x['time'],float(y)) for x,y in zip(rows,diff)],horizon)
    return result
