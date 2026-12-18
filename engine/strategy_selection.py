"""Trailing path diagnostics for a proposed paper trade. One R is initial price risk."""
import math
import numpy as np

POLICY = 'two-window-ohlc-v1'
FIELDS = ['open', 'high', 'low', 'close']


def path_r(paths, risk, reward, side):
    """Simulate each complete OHLC block from its opening price."""
    bars = np.asarray(paths, dtype=float)
    if (bars.ndim != 3 or not bars.size or bars.shape[2] != 4 or side not in (-1, 1)
            or not 0 < risk or not 0 < reward or not math.isfinite(risk+reward)
            or 1-side*risk <= 0 or 1+side*reward <= 0
            or not np.isfinite(bars).all() or (bars <= 0).any()):
        raise ValueError('Invalid path or levels')
    o,h,l,c = bars.transpose(2,0,1)
    if (h < np.maximum(o,c)).any() or (l > np.minimum(o,c)).any():
        raise ValueError('Impossible candle')
    entry = o[:, :1]
    stop, target = entry*(1-side*risk), entry*(1+side*reward)
    gap = side*(o-stop) <= 0
    fill = np.select([gap, side*(o-target) >= 0,
                      side*((l if side==1 else h)-stop) <= 0,
                      side*((h if side==1 else l)-target) >= 0],
                     [side*(o/entry-1)/risk, reward/risk, -1., reward/risk], default=np.nan)
    # Resolve opening gaps before intrabar ambiguity. Stop wins an ambiguous bar.
    hit = np.isfinite(fill)
    return np.where(hit.any(1), fill[np.arange(len(fill)), hit.argmax(1)],
                    side*(c[:,-1]/entry[:,0]-1)/risk)


def support(frame, entry, stop, target, side, horizon):
    if not isinstance(horizon,int) or horizon <= 0 or entry <= 0:
        raise ValueError('Invalid entry or horizon')
    n = min(len(frame),500)//(2*horizon)
    if n < 8:
        raise ValueError('Insufficient complete paths')
    tail = frame.iloc[-2*n*horizon:]
    if not tail.index.is_monotonic_increasing or tail.index.has_duplicates:
        raise ValueError('Invalid candle order')
    paths = tail[FIELDS].to_numpy().reshape(2*n,horizon,4)
    scores = path_r(paths, side*(entry-stop)/entry, side*(target-entry)/entry, side)
    return dict(policy=POLICY, per_window=n, older_gross_r=float(scores[:n].mean()),
                recent_gross_r=float(scores[n:].mean()))


def supported(profile, cost, floor=0.):
    return (profile.get('policy') == POLICY and profile.get('per_window',0) >= 8
            and math.isfinite(cost) and cost >= 0 and math.isfinite(floor)
            and all(math.isfinite(profile.get(k,math.nan)) and profile[k] > cost+floor
                    for k in ('older_gross_r','recent_gross_r')))
