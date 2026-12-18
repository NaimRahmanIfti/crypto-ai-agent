import socket

import pytest

from engine import feeds
from engine.agents import config
from scripts.feed_replay import run


@pytest.fixture(scope="module")
def report():
    def forbidden(*args, **kwargs):
        pytest.fail("Replay attempted network, shared hub or personal state access")

    with pytest.MonkeyPatch.context() as guard:
        guard.setattr(socket, "socket", forbidden)
        guard.setattr(config, "state_path", forbidden)
        guard.setattr(feeds.FeedHub, "start", forbidden)
        guard.setattr(feeds, "HUB", None)
        guard.setenv("ALPACA_DATA_FEED", "sip")
        result = run(rounds=20)
        assert result["replay"] == run(rounds=20)["replay"]
        return result


def test_gap_and_reordering(report):
    replay = report["replay"]
    steps = {row["scenario"]: row for row in replay["trace"]}
    assert replay["journal_counts"]["gap"] == 1
    assert replay["journal_counts"]["rest_reconciliation"] == 1
    for label in ("trade_gap", "gap_persists", "wrong_venue", "old_snapshot"):
        assert steps[label]["visible_price"] is None
    assert steps["quote_recovered"]["visible_price"] == 68421.50
    for late, prior in [("late_trade", "quote_recovered"), ("late_quote", "new_midpoint")]:
        assert steps[late]["visible_event"] == steps[prior]["visible_event"]
        assert steps[late]["visible_price"] == steps[prior]["visible_price"]


def test_disconnect_and_independent_age_limits(report):
    steps = {row["scenario"]: row for row in report["replay"]["trace"]}
    for label in ("disconnect", "expired_quote", "silent_source"):
        assert steps[label]["visible_price"] is None
    assert not steps["disconnect"]["connected"]
    assert steps["reconnected_quote"]["visible_price"] == 212.80
    assert steps["expired_quote"]["connected"] and not steps["expired_quote"]["source_stale"]
    assert steps["silent_source"]["connected"] and steps["silent_source"]["source_stale"]
    assert steps["silent_source"]["options"]["max_age"] == 60
    assert steps["stock_resumed"]["visible_price"] == 212.90
    assert steps["crypto_resumed"]["visible_price"] == 68422.25


def test_shared_reads(report):
    metrics = report["benchmark"]
    assert metrics["clients"] == 50
    assert metrics["reads"] == 50 * 20
    assert metrics["incorrect_reads"] == 0
    assert metrics["reads_per_second"] > 0
    latency = metrics["latency_us"]
    assert 0 <= latency["p50"] <= latency["p95"] <= latency["p99"]
