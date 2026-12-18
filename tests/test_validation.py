"""Synthetic isolated fixtures test bookkeeping, not trading profitability."""
from dataclasses import FrozenInstanceError, replace
import json
import sqlite3

import pytest

from engine import data
from engine import validation as v


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(v.config, "STATE", str(tmp_path))
    monkeypatch.setattr(data, "DEMO", False)
    clock = [1_800_000_000.0]
    monkeypatch.setattr(v.time, "time", lambda: clock[0])
    return clock


def spec(**kwargs):
    values = dict(name="trend", asset="crypto", horizon="intraday", timeframe="1h",
                  horizon_seconds=3600, policy_version="p1", model_version="m1",
                  rules="LONG if frozen trend>0 else NO_TRADE; code abc123",
                  training_start=1, training_end=100, selection_end=200,
                  cost_bps_per_side=15)
    return v.StrategySpec(**{**values, **kwargs})


def decision(sid, clock, **kwargs):
    return v.record_decision(sid, **{**dict(symbol="BTC", side="LONG", price=100,
                             observed_at=clock[0], inputs={"available_at": clock[0], "trend": 1},
                             versions={"policy": "p1", "model": "m1", "data": "sha256:abc"}), **kwargs})


def resolve(did, clock, **kwargs):
    return v.resolve_decision(did, **{**dict(price=110, observed_at=clock[0],
                              evidence={"source": "test fixture", "received_at": clock[0]}), **kwargs})


def test_frozen_spec_stable_hash_and_controlled_registration(ledger):
    s = spec()
    with pytest.raises(FrozenInstanceError):
        s.rules = "new rules"
    sid = v.register_strategy(s, role="champion")
    assert sid == v.version_hash(json.loads(json.dumps(v.asdict(s))))
    assert v.register_strategy(s, role="champion") == sid
    with pytest.raises(ValueError, match="revisions"):
        v.register_strategy(replace(s, rules="new rules"), role="champion")
    challenger = v.register_strategy(replace(s, rules="new rules"), champion_id=sid)
    assert challenger != sid
    with pytest.raises(ValueError, match="immutable"):
        v.register_strategy(s, champion_id=sid)
    for change in (dict(asset="stock"), dict(horizon="swing"), dict(horizon_seconds=7200), dict(cost_bps_per_side=0)):
        with pytest.raises(ValueError, match="matching"):
            v.register_strategy(replace(s, **change), champion_id=sid)
    with pytest.raises(ValueError, match="unknown"):
        v.register_strategy(replace(s, name="unregistered"))


@pytest.mark.parametrize("change", [dict(asset="mixed"), dict(horizon="all"), dict(cost_bps_per_side=-1),
                                    dict(cost_bps_per_side=float("nan")), dict(training_end=201),
                                    dict(horizon_seconds=0), dict(min_days=1.5), dict(rules="")])
def test_invalid_specs_rejected(change):
    with pytest.raises(ValueError):
        spec(**change)


def test_decisions_snapshot_hash_dedup_and_sql_immutability(ledger):
    sid = v.register_strategy(spec(), role="champion")
    source = {"available_at": ledger[0], "nested": {"value": 1}}
    did = decision(sid, ledger, inputs=source)
    assert did == decision(sid, ledger, inputs=source)
    source["nested"]["value"] = 99
    with pytest.raises(ValueError, match="conflicting"):
        decision(sid, ledger, inputs=source)
    with v._db() as con:
        row = con.execute("SELECT * FROM decisions").fetchone()
        assert v.version_hash(json.loads(row["snapshot"])) == did
        assert json.loads(row["snapshot"])["decision"]["inputs"]["nested"]["value"] == 1
        for table in ("decisions", "strategies"):
            with pytest.raises(sqlite3.IntegrityError, match="immutable"):
                con.execute(f"DELETE FROM {table}")
    ledger[0] += 3600
    resolve(did, ledger)
    with v._db() as con:
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            con.execute("UPDATE outcomes SET hash='fake'")


def test_chronology_versions_and_nonfinite_rejected(ledger):
    sid = v.register_strategy(spec(), role="champion")
    for change in (dict(observed_at=ledger[0]-1), dict(observed_at=ledger[0]+1),
                   dict(price=float("inf")), dict(inputs={"available_at": ledger[0]+1}),
                   dict(versions={"policy": "wrong", "model": "m1", "data": "d"}),
                   dict(side="BUY"), dict(inputs={})):
        with pytest.raises(ValueError):
            decision(sid, ledger, **change)
    old = ledger[0]
    ledger[0] += 301
    with pytest.raises(ValueError, match="stale"):
        decision(sid, ledger, observed_at=old)
    with pytest.raises(ValueError, match="future"):
        v.register_strategy(spec(selection_end=ledger[0]+1), role="champion")


@pytest.mark.parametrize("side,expected", [("LONG", .09685), ("SHORT", -.10315), ("NO_TRADE", 0)])
def test_resolution_costs_and_no_trade(ledger, side, expected):
    sid = v.register_strategy(spec(), role="champion")
    did = decision(sid, ledger, side=side)
    with pytest.raises(ValueError, match="not due"):
        resolve(did, ledger)
    ledger[0] += 3600
    outcome = resolve(did, ledger)
    assert outcome["net_return"] == pytest.approx(expected)
    assert resolve(did, ledger) == outcome
    with pytest.raises(ValueError, match="frozen"):
        resolve(did, ledger, price=120)
    summary = v.forward_report()["strategies"][0]
    assert summary["resolved"] == 1
    assert summary["resolved_trades"] == (side != "NO_TRADE")
    assert not summary["promotion_allowed"]


def test_exit_tolerance_receipt_and_exclusions(ledger):
    sid = v.register_strategy(spec(), role="champion")
    did = decision(sid, ledger)
    ledger[0] += 4000
    for change in (dict(observed_at=ledger[0]), dict(observed_at=ledger[0]-401),
                   dict(evidence={"source": "fixture", "received_at": ledger[0]+1}),
                   dict(evidence={"received_at": ledger[0]})):
        with pytest.raises(ValueError):
            resolve(did, ledger, **change)
    assert v.forward_report()["strategies"][0]["overdue"] == 1
    with pytest.raises(ValueError, match="reason"):
        resolve(did, ledger, status="excluded")
    v.resolve_decision(did, status="excluded", reason="No timestamped quote at target",
                       evidence={"source": "feed outage", "received_at": ledger[0]})
    result = v.forward_report()["strategies"][0]
    assert result["excluded"] == 1 and result["resolved"] == 0 and result["pending"] == 0


def test_demo_storage_isolated(ledger, monkeypatch):
    sid = v.register_strategy(spec(), role="champion")
    decision(sid, ledger)
    monkeypatch.setattr(data, "DEMO", True)
    assert v.forward_report()["trials"] == 0
    v.register_strategy(spec(), role="champion")
    assert v.forward_report()["strategies"][0]["decisions"] == 0
    monkeypatch.setattr(data, "DEMO", False)
    assert v.forward_report()["strategies"][0]["decisions"] == 1


def test_matched_challenger_uncertainty_coverage_never_promotes(ledger):
    s = spec(min_days=20, min_resolved=30, min_regimes=2)
    champion = v.register_strategy(s, role="champion")
    challenger = v.register_strategy(replace(s, rules="cash"), champion_id=champion)
    for i in range(32):
        a = decision(champion, ledger, regime="up" if i % 2 else "down")
        b = decision(challenger, ledger, side="NO_TRADE")
        ledger[0] += 3600
        resolve(a, ledger, price=95 + i % 3)
        resolve(b, ledger, price=95 + i % 3)
        ledger[0] += 86400 - 3600
    report = v.forward_report(repetitions=200)
    baseline = next(x for x in report["strategies"] if x["strategy_id"] == champion)
    assert baseline["coverage_thresholds_met"]
    assert baseline["uncertainty"]["interval"] is not None
    assert report["comparisons"][0]["paired"] == 32
    assert report["comparisons"][0]["delta_uncertainty"]["interval"][0] > 0
    assert not report["automatic_promotion"]
    assert all(not s["promotion_allowed"] for s in report["strategies"])


def test_different_exit_observations_never_paired(ledger):
    sid = v.register_strategy(spec(), role="champion")
    cid = v.register_strategy(spec(rules="cash"), champion_id=sid)
    a, b = decision(sid, ledger), decision(cid, ledger)
    ledger[0] += 3600
    resolve(a, ledger, price=101)
    resolve(b, ledger, price=102)
    comparison = v.forward_report()["comparisons"][0]
    assert comparison["paired"] == 0
    assert comparison["unpaired_challenger"] == 1


def test_bootstrap_refuses_fake_independence_and_accounts_for_overlap():
    intraday = [(1_800_000_000 + i, i / 10000) for i in range(100)]
    assert v.block_uncertainty(intraday, 3600)["interval"] is None
    days = [(i * 86400, (-1)**i / 100) for i in range(64)]
    result = v.block_uncertainty(days, 5*86400, repetitions=200)
    assert result["block_days"] == 6 and result["interval"] is not None
    assert result == v.block_uncertainty(days, 5*86400, repetitions=200)
    assert v.block_uncertainty(days, 10*86400)["interval"] is None


def test_empty_report_does_not_invent_results(ledger):
    result = v.forward_report()
    assert result["trials"] == 0 and result["strategies"] == [] and result["comparisons"] == []


def test_entry_quote_cannot_precede_consumed_information(ledger):
    sid = v.register_strategy(spec(), role="champion")
    quote_time = ledger[0]
    ledger[0] += 1
    with pytest.raises(ValueError, match="input availability"):
        decision(sid, ledger, observed_at=quote_time)


def test_short_horizon_freshness_target_and_retry(ledger):
    sid = v.register_strategy(spec(horizon_seconds=60), role="champion")
    quote = ledger[0]
    args = dict(observed_at=quote, inputs={"available_at": quote})
    ledger[0] += 6
    did = decision(sid, ledger, **args)
    target = ledger[0] + 60
    ledger[0] += 1
    assert decision(sid, ledger, **args) == did
    with pytest.raises(ValueError, match="conflicting"):
        decision(sid, ledger, side="SHORT", **args)
    with pytest.raises(ValueError, match="stale"):
        decision(sid, ledger, symbol="ETH", **args)
    with pytest.raises(ValueError, match="stale"):
        decision(sid, ledger, inputs={"available_at": quote - 301})
    ledger[0] = quote + 60
    with pytest.raises(ValueError, match="not due"):
        resolve(did, ledger)
    ledger[0] = target + 6
    assert resolve(did, ledger, observed_at=target)["status"] == "resolved"


@pytest.mark.parametrize("receipt_delay", [0, 6])
def test_late_exit_receipt_or_recording_cannot_backfill(ledger, receipt_delay):
    sid = v.register_strategy(spec(max_exit_delay_seconds=5), role="champion")
    did = decision(sid, ledger)
    target = ledger[0] + 3600
    ledger[0] = target + 6
    with pytest.raises(ValueError, match="tolerance"):
        resolve(did, ledger, observed_at=target,
                evidence={"source": "fixture", "received_at": target + receipt_delay})
    assert v.forward_report()["strategies"][0]["overdue"] == 1


def test_overdue_blocks_otherwise_sufficient_coverage(ledger):
    sid = v.register_strategy(spec(min_resolved=1, min_days=1, min_regimes=1), role="champion")
    did = decision(sid, ledger, regime="up")
    ledger[0] += 3600
    resolve(did, ledger)
    decision(sid, ledger, side="NO_TRADE")
    assert v.forward_report()["strategies"][0]["coverage_thresholds_met"]
    ledger[0] += 3600
    summary = v.forward_report()["strategies"][0]
    assert summary["overdue"] == 1 and not summary["coverage_thresholds_met"]


def test_legacy_late_record_is_preserved_but_unscored(ledger):
    sid = v.register_strategy(spec(min_resolved=1, min_days=1, min_regimes=1), role="champion")
    did = decision(sid, ledger, regime="up")
    target = ledger[0] + 3600
    outcome = dict(status="resolved", observed_at=target, price=110, net_return=.09,
                   evidence={"source": "fixture", "received_at": target})
    ledger[0] = target + 301
    with v._db() as con:
        con.execute("INSERT INTO outcomes VALUES (?,?,?,?)",
                    (did, ledger[0], v._json(outcome), v.version_hash(outcome)))
    summary = v.forward_report()["strategies"][0]
    assert summary["timing_violations"] == 1 and summary["resolved"] == 0
    assert not summary["coverage_thresholds_met"]
    with v._db() as con:
        assert con.execute("SELECT snapshot FROM outcomes").fetchone()[0] == v._json(outcome)


def test_recording_deadline_checked_after_processing(ledger, monkeypatch):
    sid = v.register_strategy(spec(max_exit_delay_seconds=5), role="champion")
    did = decision(sid, ledger)
    ledger[0] += 3605
    original = v.version_hash

    def delayed_hash(value):
        ledger[0] += 1
        return original(value)

    monkeypatch.setattr(v, "version_hash", delayed_hash)
    with pytest.raises(ValueError, match="recording"):
        resolve(did, ledger)
    assert v.forward_report()["strategies"][0]["pending"] == 1
