# Frozen forward validation

`engine.validation` owns a new `config.state_path("validation.db")` ledger. It does
not read, regrade, migrate or change either existing journal. Demo mode gets its
own `state/demo/validation.db`; `QUANT_STATE_DIR` overrides the root as elsewhere.
SQLite UPDATE/DELETE triggers protect all three append-only tables. SHA-256
hashes identify canonical spec and decision snapshots; outcomes carry a separate
hash. These are local integrity controls, not protection from a database owner
who can drop triggers. Input objects must be finite, JSON-serializable snapshots.

## Integration contract

```python
from engine.validation import StrategySpec, register_strategy, record_decision, resolve_decision

spec = StrategySpec(
    name="crypto-trend", asset="crypto", horizon="intraday", timeframe="1h",
    horizon_seconds=21600, policy_version="policy-source-sha",
    model_version="model-artifact-sha", rules="Exact rules plus config/source hash",
    training_start=training_start, training_end=training_end,
    selection_end=last_inspected_outcome_time, cost_bps_per_side=15,
)
strategy_id = register_strategy(spec, role="champion")
decision_id = record_decision(
    strategy_id, symbol="BTC", side="LONG", price=quote_price,
    observed_at=quote_event_time,
    inputs={"available_at": latest_input_receipt_time,
            "features": feature_snapshot, "news": first_seen_news_snapshot,
            "macro": macro_vintage_snapshot},
    versions={"policy": spec.policy_version, "model": spec.model_version,
              "data": input_data_hash},
    regime=entry_regime, reason=decision_reason,
)
# Later, only when an actual timestamped observation is available:
resolve_decision(decision_id, price=exit_quote_price,
                 observed_at=exit_quote_event_time,
                 evidence={"source": provider_name, "received_at": receipt_time})
```

Register before requesting the entry quote: observations preceding registration
or the last inspected outcome are rejected. The issue timestamp comes from the
server clock and cannot be supplied/backdated. All timestamps are Unix seconds.
Target time is entry observation plus frozen horizon seconds, measured in elapsed
time (not exchange sessions). If stock targets land outside sessions, record an
explicit exclusion when no valid observation exists; do not substitute a later
session beyond the tolerance. This initial fixed-duration evaluator is not a
session-aware execution simulator.

One spec covers exactly one asset class, holding category, timeframe, cost model
and rule/model version. Separate stock/crypto intraday, swing and investment
trials; no universal strategy or pooled accuracy. `rules` must contain the actual
configuration or its stable fingerprint, not a mutable display name. Training and
selection windows are caller declarations: the ledger cannot establish that the
operator has truly left future data untouched. Model changes require a new spec.

Pass `NO_TRADE` to preserve abstentions. A quote-to-quote zero return for cash is
included in matched policy comparisons; abstentions never count as resolved trades
for sample thresholds. First-seen evidence must come from ingestion; recording a
snapshot here cannot reconstruct missing historical receipt times. `available_at`
must be the latest availability time among every input actually used.

Register changed rules as `register_strategy(new_spec, champion_id=strategy_id)`.
Only matching asset/horizon/timeframe/cost/exit scopes can be compared. Registration
is idempotent by spec hash; identical decision payloads at the same quote timestamp
are idempotent. Conflicting duplicates fail. A reference named `champion` is merely
the incumbent, not validated as profitable. There is no promotion or live execution
API; changing a champion requires a separately reviewed implementation. Frozen
rollback criteria are recorded for review, never interpreted as automatic trades.

Outcome entry is explicit and immutable. It requires a source, receipt timestamp,
and observed price/time at or after target within the frozen exit-delay tolerance.
For missing/invalid observations, call `resolve_decision(id, status="excluded",
reason="specific reason", evidence={"source": "feed monitor", "received_at": now})`
after target. There is no automatic synthetic replacement or journal import.

## Reporting

```sh
.venv/bin/python scripts/forward_report.py
.venv/bin/python scripts/forward_report.py --json
.venv/bin/python scripts/forward_report.py --demo --json
```

The script reports actual ledger contents, including empty trials, pending,
overdue, excluded and NO TRADE counts, resolved fraction, trade-day/regime
coverage, frozen specs and registration times. It does not fetch prices or infer
unobserved outcomes. Tests use a temporary state directory and synthetic fixtures;
test results are not forward evidence.

Returns are fixed-horizon signed simple returns for one unit, less frozen entry
and exit notional costs. They are not actual fills, stop/target execution, funding,
borrow, dividend liabilities, portfolio returns or annualized Sharpe. Pairing
requires identical symbol, entry event timestamp, horizon, entry price and exit
price/time. Unmatched outcomes stay visible and are excluded from paired deltas.
Caller/provider provenance still needs auditing; matching numbers cannot verify
market data authenticity.

Uncertainty uses chronological UTC-day clusters retaining all same-day symbols,
with moving blocks of at least two days and longer than the holding horizon.
The estimator is the mean return per resolved decision, with a 95% percentile
interval from a deterministic bootstrap. At least 30 observations and the greater
of 20 days or eight full blocks are required; otherwise the interval is unavailable.
Sparse observations use observed-day order. Dependence beyond block length,
missingness, repeated looks and multiple trials are not corrected. The full trial
registry is shown to expose selection, not to claim multiplicity control.

Minimum traded samples, active trade days and known regimes are frozen coverage
checks only. Even passing all checks and observing a positive interval never
promotes a candidate. Independent review must assess untouched data, dependence,
matched coverage, costs, repeated selection and the spec's rollback criteria.
