"""Synthetic holdouts only."""
import json
from itertools import combinations
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from engine.exposure_control import _entries, matched_control


def bars(n):
    return pd.DataFrame({"open": np.full(n, 100.)},
                        index=pd.date_range("2024-01-01", periods=n, freq="4h"))


def test_every_small_schedule_has_exactly_one_compressed_subset():
    for n in range(8, 25):
        for k in range(1, 4):
            expected = [s for s in combinations(range(2, n - 6), k)
                        if all(b - a >= 6 for a, b in zip(s, s[1:]))]
            rng = Mock()
            if not expected:
                with pytest.raises(ValueError):
                    _entries(n, k, rng)
                continue
            rng.sample.side_effect = lambda slots, count: slots[:count]
            _entries(n, k, rng)
            slots, count = rng.sample.call_args.args
            assert count == k
            subsets = list(combinations(slots, count))
            rng.sample.side_effect = [subset[::-1] for subset in subsets]
            found = [tuple(_entries(n, k, rng)) for _ in subsets]
            assert found == expected


def test_forced_adjacent_holds_pay_both_sides_each_time():
    frame = bars(15)
    frame.iloc[[0, 1, 2, 8, 14], 0] = [1, 2, 100, 150, 120]
    result = matched_control(frame, 2, 25, 0, draws=5)
    net = 1.2 * .9975**4 - 1
    assert result["median_net"] == pytest.approx(net)
    assert result["interval95"] == pytest.approx([net, net])
    assert result["percentile"] == 0


def test_strict_ties_and_defaults():
    assert matched_control(bars(9), 1, 0, 0) == dict(
        median_net=0, interval95=[0, 0], percentile=0, draws=2000, seed=42)


def test_no_inference():
    assert matched_control(bars(0), 0, 15, None) == dict(
        median_net=None, interval95=None, percentile=None, draws=0, seed=42)


def test_all_three_two_trade_schedules(monkeypatch):
    frame = bars(16)
    frame.iloc[[8, 9, 14, 15], 0] = [200, 100, 125, 150]
    samples = iter([(2, 3), (2, 4), (3, 4)])
    monkeypatch.setattr("engine.exposure_control.Random.sample", lambda *args: next(samples))
    # Entries (2,8), (2,9), (3,9) give nets .25, 2, .5.
    result = matched_control(frame, 2, 0, .5, draws=3)
    assert result["median_net"] == .5
    assert result["interval95"] == pytest.approx([.2625, 1.925])
    assert result["percentile"] == 1 / 3


def test_reproducible_json():
    frame = bars(50)
    frame["open"] = np.arange(50) + 10
    result = matched_control(frame, 4, 15, 1, seed=7, draws=101)
    json.dumps(result, allow_nan=False)
    assert result == matched_control(frame, 4, 15, 1, seed=7, draws=101)
    assert result["seed"] == 7 and result["draws"] == 101


@pytest.mark.parametrize("count, draws", [(2, 1), (-1, 1), (1, 0)])
def test_invalid_counts(count, draws):
    with pytest.raises(ValueError):
        matched_control(bars(14), count, 0, 0, draws=draws)
