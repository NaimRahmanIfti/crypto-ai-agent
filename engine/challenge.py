"""Paired four-hour crypto spot replay. No broker, journal or promotion path."""
import numpy as np

from .controlled_learning import blend
from .evidence_trial import _arm, _metrics


def _difference(paths):
    # Each row is one complete decision, including cash time and both fees.
    periods = np.stack(paths, axis=-1).reshape(-1, 11, 2).prod(axis=1)
    n = len(periods)
    net = periods.prod(axis=0) - 1
    changed = int((periods[:, 0] != periods[:, 1]).sum())
    out = dict(net_delta=float(net[1] - net[0]), different_returns=changed, interval95=None)
    if n >= 10 and changed:
        # Sample paired circular blocks of five decisions to preserve local dependence.
        starts = np.random.default_rng(42).integers(n, size=(2000, (n+4)//5, 1))
        idx = ((starts + np.arange(5)) % n).reshape(2000, -1)[:, :n]
        draws = periods[idx].prod(axis=1)
        out['interval95'] = np.quantile(draws[:, 1] - draws[:, 0], [.025, .975]).tolist()
    return out


def compare(df, rows, changes):
    if not rows:
        raise ValueError('No complete decisions')
    start = rows[0]['start']
    if start < 0 or start + len(rows)*11 >= len(df):
        raise ValueError('Missing exit price')
    for i, row in enumerate(rows):
        if row['start'] != start + i*11 or row['end'] != row['start'] + 10:
            raise ValueError('Misaligned decision or horizon')
    bars = df.iloc[start:start + len(rows)*11 + 1]
    prices = bars[['open', 'close']].to_numpy()
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError('Invalid prices')
    scores = np.array([[blend(r['factors'], w) for w in ({}, changes)] for r in rows])
    if not np.isfinite(scores).all():
        raise ValueError('Invalid scores')
    longs = scores > .12
    result = dict(first_bar=bars.index[0].isoformat(), last_exit=bars.index[-1].isoformat(),
                  decisions=len(rows), changed_entries=int((longs[:, 0] != longs[:, 1]).sum()),
                  shared_entries=int(longs.all(axis=1).sum()), promotion_allowed=False)
    for case, bps in [('gross', 0), ('normal', 15), ('stress', 30)]:
        paths = []
        summary = dict(cost_bps_per_side=bps)
        for col, name in enumerate(('champion', 'challenger')):
            signals = np.zeros(len(bars), dtype=bool)
            signals[:-1:11] = longs[:, col]
            fills = []
            # Skip the first bar after each signal. Exit at the open after target close.
            stats, path = _arm(bars, signals, 1 - bps/10000, fills=fills, hold=9)
            if stats['trade_count'] != int(signals.sum()):
                raise ValueError('Incomplete or overlapping fills')
            paths.append(path[1:])
            summary[name] = _metrics(path[1:], [1 + f[3] for f in fills], stats['exposed_bars'])
        summary['paired'] = _difference(paths)
        result[case] = summary
    return result
