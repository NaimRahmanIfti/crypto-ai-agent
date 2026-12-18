"""Append-only, paper-only forward strategy validation. Never promotes policies.

This ledger measures fixed-horizon quote-to-quote returns after frozen modeled
costs, not fills or portfolio P&L. Existing paper and prediction journals are untouched.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import sqlite3
import time

import numpy as np

from .agents import config


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def version_hash(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _number(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")
    return value


@dataclass(frozen=True)
class StrategySpec:
    name: str
    asset: str
    horizon: str                     # intraday | swing | investment
    timeframe: str
    horizon_seconds: int
    policy_version: str
    model_version: str
    rules: str                      # exact frozen rules / configuration fingerprint
    training_start: float
    training_end: float
    selection_end: float            # last inspected outcome, not just model train end
    cost_bps_per_side: float
    max_input_age_seconds: int = 300
    max_exit_delay_seconds: int = 300
    min_resolved: int = 100
    min_days: int = 90
    min_regimes: int = 2
    rollback_rule: str = "Manual review; disable on data invalidity or risk-limit breach."

    def __post_init__(self):
        if self.asset not in {"stock", "crypto"} or self.horizon not in {"intraday", "swing", "investment"}:
            raise ValueError("separate stock/crypto and intraday/swing/investment specifications required")
        for key in ("name", "timeframe", "policy_version", "model_version", "rules", "rollback_rule"):
            if not isinstance(getattr(self, key), str) or not getattr(self, key).strip():
                raise ValueError(f"{key} required")
        for key in ("horizon_seconds", "max_input_age_seconds", "max_exit_delay_seconds", "min_resolved", "min_days", "min_regimes"):
            val = getattr(self, key)
            _number(val, key, 1)
            if not isinstance(val, int):
                raise ValueError(f"{key} must be an integer")
        for key in ("training_start", "training_end", "selection_end", "cost_bps_per_side"):
            _number(getattr(self, key), key)
        if not self.training_start <= self.training_end <= self.selection_end:
            raise ValueError("training_start <= training_end <= selection_end required")


@contextmanager
def _db():
    # Resolve on every call: config and demo mode may change within the process.
    con = sqlite3.connect(config.state_path("validation.db"), timeout=30)
    con.row_factory = sqlite3.Row
    try:
        con.execute("PRAGMA foreign_keys=ON")
        con.executescript("""
            CREATE TABLE IF NOT EXISTS strategies (
                id TEXT PRIMARY KEY, registered REAL NOT NULL, role TEXT NOT NULL,
                champion_id TEXT REFERENCES strategies(id), spec TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS decisions (
                id TEXT PRIMARY KEY, strategy_id TEXT NOT NULL REFERENCES strategies(id),
                opportunity TEXT NOT NULL, created REAL NOT NULL, snapshot TEXT NOT NULL,
                UNIQUE(strategy_id, opportunity));
            CREATE TABLE IF NOT EXISTS outcomes (
                decision_id TEXT PRIMARY KEY REFERENCES decisions(id),
                created REAL NOT NULL, snapshot TEXT NOT NULL, hash TEXT NOT NULL);
        """)
        for table in ("strategies", "decisions", "outcomes"):
            for action in ("UPDATE", "DELETE"):
                con.execute(f"CREATE TRIGGER IF NOT EXISTS immutable_{table}_{action} BEFORE {action} ON {table} "
                            "BEGIN SELECT RAISE(ABORT, 'validation records are immutable'); END")
        with con:
            yield con
    finally:
        con.close()


def _strategy(con, strategy_id):
    row = con.execute("SELECT * FROM strategies WHERE id=?", (strategy_id,)).fetchone()
    if row is None:
        raise ValueError("unknown strategy")
    return dict(row), StrategySpec(**json.loads(row["spec"]))


def _comparison_scope(spec):
    return (spec.asset, spec.horizon, spec.timeframe, spec.horizon_seconds,
            spec.cost_bps_per_side, spec.max_exit_delay_seconds)


def register_strategy(spec: StrategySpec | dict, *, role="challenger", champion_id=None):
    """Freeze a trial before new decisions. Champion means reference, not proven edge.

    Identical registration is idempotent. Changing any spec field creates a new trial.
    A challenger must reference a registered champion in the same evaluation scope.
    """
    spec = spec if isinstance(spec, StrategySpec) else StrategySpec(**spec)
    if role not in {"champion", "challenger"} or (role == "champion" and champion_id is not None):
        raise ValueError("invalid role/champion reference")
    sid = version_hash(asdict(spec))
    now = time.time()
    if spec.selection_end > now:
        raise ValueError("selection boundary is in the future")
    with _db() as con:
        con.execute("BEGIN IMMEDIATE")
        if role == "challenger":
            reference, baseline = _strategy(con, champion_id)
            if reference["role"] != "champion" or _comparison_scope(spec) != _comparison_scope(baseline):
                raise ValueError("challenger requires a champion with matching asset/horizon/cost/exit scope")
        old = con.execute("SELECT * FROM strategies WHERE id=?", (sid,)).fetchone()
        if old:
            if (old["role"], old["champion_id"]) != (role, champion_id):
                raise ValueError("existing trial role is immutable")
            return sid
        # One reference per name/scope; revisions must enter as challengers.
        if role == "champion":
            for row in con.execute("SELECT spec FROM strategies WHERE role='champion'"):
                other = StrategySpec(**json.loads(row[0]))
                if (other.name, other.asset, other.horizon, other.timeframe) == (spec.name, spec.asset, spec.horizon, spec.timeframe):
                    raise ValueError("register revisions as challengers; automatic promotion is disabled")
        con.execute("INSERT INTO strategies VALUES (?,?,?,?,?)", (sid, now, role, champion_id, _json(asdict(spec))))
    return sid


def _window(spec, tolerance):
    # A permissive spec must not consume a substantial fraction of a short horizon.
    return min(tolerance, 300, spec.horizon_seconds / 10)


def _deadline(spec, decision):
    return decision["target_at"] + _window(spec, spec.max_exit_delay_seconds)


def record_decision(strategy_id: str, *, symbol: str, side: str, price: float,
                    observed_at: float, inputs: dict, versions: dict,
                    regime="unknown", reason=""):
    """Freeze the input snapshot NOW; no caller-supplied issue/backdate timestamp.

    observed_at is the actual entry quote event time (not an old candle open).
    inputs must include available_at (latest availability of any consumed input).
    versions requires policy/model/data; policy and model must match the frozen spec.
    Same strategy/symbol/quote time is idempotent only for identical payloads.
    """
    with _db() as con:
        con.execute("BEGIN IMMEDIATE")
        return _record_decision(con, strategy_id, symbol, side, price, observed_at, inputs, versions, regime, reason)


def _record_decision(con, strategy_id, symbol, side, price, observed_at, inputs, versions, regime, reason):
    _number(price, "price", 1e-12)
    _number(observed_at, "observed_at")
    if side not in {"LONG", "SHORT", "NO_TRADE"} or not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("symbol and LONG/SHORT/NO_TRADE side required")
    if not isinstance(inputs, dict) or not isinstance(versions, dict):
        raise ValueError("inputs and versions must be dictionaries")
    available = _number(inputs.get("available_at"), "inputs.available_at")
    if not isinstance(regime, str) or not isinstance(reason, str):
        raise ValueError("regime/reason must be strings")
    trial, spec = _strategy(con, strategy_id)
    now = time.time()
    if not trial["registered"] <= observed_at <= now or observed_at <= spec.selection_end:
        raise ValueError("entry observation must follow registration/selection and not be future")
    if versions.get("policy") != spec.policy_version or versions.get("model") != spec.model_version or not versions.get("data"):
        raise ValueError("matching policy/model and nonempty data version required")
    # Preserve the original quote-based key across retries and legacy rows.
    opportunity = version_hash([symbol.upper(), spec.asset, observed_at, observed_at + spec.horizon_seconds])
    payload = dict(strategy_id=strategy_id, symbol=symbol.upper(), asset=spec.asset,
                   side=side, price=price, observed_at=observed_at,
                   inputs=inputs, versions=versions, regime=regime, reason=reason)
    old = con.execute("SELECT * FROM decisions WHERE strategy_id=? AND opportunity=?", (strategy_id, opportunity)).fetchone()
    if old:
        frozen = json.loads(old["snapshot"])["decision"]
        frozen.pop("target_at")
        if frozen != json.loads(_json(payload)):
            raise ValueError("conflicting duplicate decision")
        return old["id"]
    if (available > now or now - available > spec.max_input_age_seconds
            or now - observed_at > _window(spec, spec.max_input_age_seconds)):
        raise ValueError("future inputs or stale inputs/entry quote")
    if observed_at < available:
        raise ValueError("entry observation precedes input availability")
    payload["target_at"] = now + spec.horizon_seconds
    snapshot = _json(dict(created_at=now, decision=payload))
    did = version_hash(json.loads(snapshot))
    con.execute("INSERT INTO decisions VALUES (?,?,?,?,?)", (did, strategy_id, opportunity, now, snapshot))
    return did


def resolve_decision(decision_id: str, *, price: float | None = None,
                     observed_at: float | None = None, evidence: dict,
                     status="resolved", reason=""):
    """Append one observed outcome or explicit exclusion. Never rewrites decisions.

    evidence requires source and received_at. Quote event time must be at/after
    target and within the frozen tolerance. Callers supply actual observations;
    there is deliberately no synthetic/provider fallback or historical backfill.
    """
    with _db() as con:
        con.execute("BEGIN IMMEDIATE")
        return _resolve_decision(con, decision_id, price, observed_at, evidence, status, reason)


def _resolve_decision(con, decision_id, price, observed_at, evidence, status, reason):
    if status not in {"resolved", "excluded"}:
        raise ValueError("status must be resolved or excluded")
    if not isinstance(evidence, dict) or not evidence.get("source"):
        raise ValueError("outcome source required")
    received = _number(evidence.get("received_at"), "evidence.received_at")
    row = con.execute("SELECT * FROM decisions WHERE id=?", (decision_id,)).fetchone()
    if row is None:
        raise ValueError("unknown decision")
    d = json.loads(row["snapshot"])["decision"]
    _, spec = _strategy(con, row["strategy_id"])
    now = time.time()
    if received > now:
        raise ValueError("future receipt timestamp")
    if now < d["target_at"] or received < d["target_at"]:
        raise ValueError("outcome is not due")
    net = gross = None
    if status == "resolved":
        _number(price, "price", 1e-12)
        _number(observed_at, "observed_at")
        if not d["target_at"] <= observed_at <= received <= _deadline(spec, d):
            raise ValueError("exit observation outside frozen target tolerance")
        direction = {"LONG": 1, "SHORT": -1, "NO_TRADE": 0}[d["side"]]
        gross = direction * (price / d["price"] - 1)
        # Cost charged on entry and actual exit notional for a one-unit position.
        net = gross - (spec.cost_bps_per_side / 10000 * (1 + price / d["price"]) if direction else 0)
        _number(abs(net), "absolute net return")
    elif not reason:
        raise ValueError("excluded outcomes require a reason")
    outcome = dict(status=status, price=price, observed_at=observed_at,
                   evidence=evidence, reason=reason, gross_return=gross, net_return=net)
    encoded = _json(outcome)
    old = con.execute("SELECT snapshot FROM outcomes WHERE decision_id=?", (decision_id,)).fetchone()
    if old:
        if old[0] != encoded:
            raise ValueError("outcome already frozen")
        return outcome
    digest = version_hash(outcome)
    recorded = time.time()
    if recorded < received:
        raise ValueError("recording precedes receipt")
    if status == "resolved" and recorded > _deadline(spec, d):
        raise ValueError("exit recording outside frozen target tolerance")
    con.execute("INSERT INTO outcomes VALUES (?,?,?,?)", (decision_id, recorded, encoded, digest))
    return outcome


def block_uncertainty(samples, horizon_seconds, *, repetitions=2000, seed=17):
    """Percentile moving-block bootstrap of chronological UTC-day clusters.

    samples: (entry timestamp, return) pairs. Retains cross-symbol/day dependence
    and adjacent days for overlapping horizons. No independent-trade assumption.
    Sparse days are clustered in observed-day order; long-memory dependence and
    selection/multiple testing remain unmodeled. CI is descriptive, never a gate.
    """
    days = {}
    for timestamp, value in samples:
        days.setdefault(int(timestamp // 86400), []).append(value)
    values = [days[d] for d in sorted(days)]
    block = max(2, math.ceil(horizon_seconds / 86400) + 1)
    result = dict(method="UTC-day moving-block bootstrap", n=len(samples), days=len(days),
                  block_days=block, confidence=0.95, interval=None,
                  mean=float(np.mean([x[1] for x in samples])) if samples else None)
    if len(samples) < 30 or len(days) < max(20, 8 * block):
        return {**result, "reason": "insufficient observations/day blocks for uncertainty"}
    if repetitions < 200:
        raise ValueError("at least 200 bootstrap repetitions required")
    totals = np.array([sum(v) for v in values])
    counts = np.array([len(v) for v in values])
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(repetitions):
        starts = rng.integers(0, len(values) - block + 1, size=math.ceil(len(values) / block))
        ix = np.concatenate([np.arange(s, s + block) for s in starts])[:len(values)]
        estimates.append(float(totals[ix].sum() / counts[ix].sum()))
    result["interval"] = [float(x) for x in np.quantile(estimates, [.025, .975])]
    return result


def forward_report(*, repetitions=2000):
    """Report every registered trial, missing coverage and paired challenger deltas."""
    with _db() as con:
        # One read transaction prevents mixed decision/outcome snapshots.
        con.execute("BEGIN")
        trials = [dict(r) for r in con.execute("SELECT * FROM strategies ORDER BY registered,id")]
        rows = [dict(r) for r in con.execute("SELECT d.*, o.snapshot AS outcome, o.created AS recorded FROM decisions d LEFT JOIN outcomes o ON o.decision_id=d.id ORDER BY d.created,d.id")]
        now = time.time()
    grouped = {t["id"]: [] for t in trials}
    specs = {t["id"]: StrategySpec(**json.loads(t["spec"])) for t in trials}
    for row in rows:
        row["decision"] = json.loads(row["snapshot"])["decision"]
        row["outcome"] = json.loads(row["outcome"]) if row["outcome"] else None
        # Audit historical rows in place without changing frozen hashes or targets.
        spec = specs[row["strategy_id"]]
        d, outcome = row["decision"], row["outcome"]
        row["timely"] = (
            d["target_at"] == row["created"] + spec.horizon_seconds
            and row["created"] - d["observed_at"] <= _window(spec, spec.max_input_age_seconds)
            and row["created"] - d["inputs"]["available_at"] <= spec.max_input_age_seconds
        )
        if outcome and outcome["status"] == "resolved":
            row["timely"] &= (d["target_at"] <= outcome["observed_at"]
                              <= outcome["evidence"]["received_at"] <= row["recorded"] <= _deadline(spec, d))
        grouped[row["strategy_id"]].append(row)
    summaries, comparisons = [], []
    for trial in trials:
        spec = specs[trial["id"]]
        entries = grouped[trial["id"]]
        scored = [r for r in entries if r["timely"] and r["outcome"] and r["outcome"]["status"] == "resolved"]
        traded = [r for r in scored if r["decision"]["side"] != "NO_TRADE"]
        samples = [(r["decision"]["observed_at"], r["outcome"]["net_return"]) for r in scored]
        days = len({int(r["decision"]["observed_at"] // 86400) for r in traded})
        regimes = sorted({r["decision"]["regime"] for r in traded} - {"unknown", ""})
        excluded = sum(bool(r["outcome"] and r["outcome"]["status"] == "excluded") for r in entries)
        unresolved = [r for r in entries if not r["outcome"]]
        overdue = sum(r["decision"]["target_at"] <= now for r in unresolved)
        violations = sum(not r["timely"] for r in entries)
        missed = 0
        if spec.policy_version == 'spot-swing-forward-v1':
            family = trial["champion_id"] or trial["id"]
            anchor = max(t["registered"] for t in trials if (t["champion_id"] or t["id"]) == family
                         and specs[t["id"]].model_version == spec.model_version)
            schedule = json.loads(spec.rules)
            completed = max(0, math.ceil((now-anchor-schedule['window'])/schedule['cadence']))
            observed = {r['decision']['inputs']['slot'] for r in entries}
            missed = completed - sum(0 <= slot < completed for slot in observed)
        coverage_met = (not overdue and not violations and not missed and not excluded
                        and len(traded) >= spec.min_resolved
                        and days >= spec.min_days and len(regimes) >= spec.min_regimes)
        summaries.append(dict(strategy_id=trial["id"], role=trial["role"], champion_id=trial["champion_id"],
                              registered_at=trial["registered"], spec=asdict(spec), decisions=len(entries),
                              resolved=len(scored), resolved_trades=len(traded), no_trade=sum(r["decision"]["side"] == "NO_TRADE" for r in entries),
                              missed_windows=missed, excluded=excluded, pending=len(unresolved), overdue=overdue, timing_violations=violations,
                              resolved_fraction=len(scored)/len(entries) if entries else None,
                              trade_days=days, regimes=regimes, coverage_thresholds_met=coverage_met,
                              evidence_status="manual independent review required" if coverage_met else "insufficient forward coverage",
                              uncertainty=block_uncertainty(samples, spec.horizon_seconds, repetitions=repetitions),
                              promotion_allowed=False))
        if trial["role"] == "challenger":
            ref = {r["opportunity"]: r for r in grouped[trial["champion_id"]] if r["timely"] and r["outcome"] and r["outcome"]["status"] == "resolved"}
            pairs = []
            for r in scored:
                b = ref.get(r["opportunity"])
                # Same entry and exit observations: otherwise differences confound signals with execution.
                if b and b["decision"]["price"] == r["decision"]["price"] and all(b["outcome"][k] == r["outcome"][k] for k in ("price", "observed_at")):
                    pairs.append((r["decision"]["observed_at"], r["outcome"]["net_return"] - b["outcome"]["net_return"]))
            comparisons.append(dict(challenger_id=trial["id"], champion_id=trial["champion_id"],
                                    paired=len(pairs), unpaired_challenger=len(scored)-len(pairs),
                                    champion_resolved=len(ref),
                                    delta_uncertainty=block_uncertainty(pairs, spec.horizon_seconds, repetitions=repetitions)))
    return dict(generated_at=now, storage=config.state_path("validation.db"), trials=len(trials),
                strategies=summaries, comparisons=comparisons, automatic_promotion=False,
                limitations=["Fixed-horizon quote returns after modeled costs; not executable fills or portfolio returns.",
                             "Targets start at decision recording. Entry quote age and exit delay are capped at the configured limit, 300 seconds or 10% of horizon, whichever is shortest.",
                             "Exit observation, receipt and recording must fit the window. Source timestamps are caller-reported and rely on synchronized clocks.",
                             "Overdue decisions block coverage. Historical timing violations remain immutable, block coverage and are omitted from scoring and pairs.",
                             "No historical journal import; missing/excluded outcomes can bias resolved-only results.",
                             "Intervals are descriptive, unadjusted for multiple trials, repeated looks or long-memory dependence.",
                             "Coverage thresholds do not prove independence or adequate evidence. No automatic promotion."])
