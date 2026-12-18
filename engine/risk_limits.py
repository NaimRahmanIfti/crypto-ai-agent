"""Paper risk estimates from completed bars. Never fetch data under the account lock."""
import math

import numpy as np


def snapshot(close, timeframe, horizon):
    values = close.iloc[-61:]
    if (len(values) < 31 or not values.index.is_monotonic_increasing or
            not values.index.is_unique or not np.isfinite(values).all() or (values <= 0).any()):
        raise ValueError('Need at least 30 valid completed returns')
    returns = np.diff(np.log(values.to_numpy(dtype=float)))
    vol = float(returns[-20:].std(ddof=1) * math.sqrt(horizon))
    if not math.isfinite(vol) or vol <= 0:
        raise ValueError('No measurable volatility')
    return dict(timeframe=timeframe, horizon_vol=vol,
                returns={str(int(t.timestamp())): float(r) for t, r in zip(values.index[1:], returns)})


def correlated(a, b, side_a, side_b, threshold):
    """Unknown dependence consumes the cluster budget, including legacy plans."""
    if not a or not b or a.get('timeframe') != b.get('timeframe'):
        return True
    x, y = a.get('returns', {}), b.get('returns', {})
    times = sorted(x.keys() & y.keys())
    if len(times) < 30:
        return True
    u, v = np.array([[series[t] for t in times] for series in (x, y)], dtype=float)
    if not np.isfinite([u, v]).all() or not u.std() or not v.std():
        return True
    rho = float(np.corrcoef(u, v)[0, 1])
    return not math.isfinite(rho) or (rho if side_a == side_b else -rho) >= threshold
