"""Offline random-entry benchmark for an already sliced chronological 4h holdout."""
from operator import index
from random import Random

import numpy as np


def _entries(n, count, rng):
    # Subtracting 5*i from entry i bijects six-apart schedules with ordinary
    # subsets. Every subset has count! permutations under uniform sampling.
    slots = range(2, n - 6 - 5 * (count - 1))
    if len(slots) < count:
        raise ValueError("Too few holdout bars for trade_count")
    return [slot + 5 * i for i, slot in enumerate(sorted(rng.sample(slots, count)))]


def matched_control(bars, trade_count, cost_bps, observed_net, seed=42, draws=2000):
    """Compound six-bar open-to-open longs. Net returns and percentile are fractions.

    bars supplies the holdout open column in chronological order. Zero trades
    yield no inference and zero completed draws.
    """
    count, seed, draws = map(index, (trade_count, seed, draws))
    cost = float(cost_bps)
    if count < 0 or not 0 <= cost < 10000:
        raise ValueError("Expected nonnegative trade_count and cost_bps in [0, 10000)")
    if count == 0:
        return dict(median_net=None, interval95=None, percentile=None, draws=0, seed=seed)
    observed = float(observed_net)
    if draws <= 0 or not np.isfinite(observed):
        raise ValueError("Expected positive draws and finite observed_net")

    opens = np.asarray(bars["open"], dtype=float)
    if opens.ndim != 1 or not np.isfinite(opens).all() or (opens <= 0).any():
        raise ValueError("Expected finite positive opens")
    rng = Random(seed)
    fees = (1 - cost / 10000) ** 2
    with np.errstate(over="raise", invalid="raise"):
        factors = opens[6:] / opens[:-6] * fees
        nets = np.empty(draws)
        for i in range(draws):
            entries = _entries(len(opens), count, rng)
            nets[i] = factors[entries].prod() - 1
    low, median, high = np.quantile(nets, [.025, .5, .975]).tolist()
    return dict(median_net=median, interval95=[low, high],
                percentile=float(np.mean(nets < observed)), draws=draws, seed=seed)
