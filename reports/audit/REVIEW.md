# Quant AI Terminal — engineering, quant and product audit

Audit completed against the working tree on `rebuild-quant-terminal`; changes are local, not pushed. Real broker execution remains absent. This is an internal paper simulator, not a production trading system or an independently validated profitable strategy.

## Top five reasons and fixes

Ranked by observed loss contribution where measurable, then likely operational importance. These are not five separately estimated causal P&L amounts.

| Priority | Finding and evidence | Change made |
|---|---|---|
| 1 | Costs destroy small moves. Shadow gross P&L was -$1,078.86; modeled costs added $3,416.21 to the loss. One-minute gross was +$10.94, net -$1,014.33. | Net replay gate, cost-inclusive sizing/fill risk, consistent main-backtest costs; weak signals remain research-only. |
| 2 | The rules have no established net edge. Shadow win rate 22.88%, mean winner $10.51 versus mean loser -$13.22, PF 0.236. Historical strategy-selection data was reused. | Removed hardcoded edge claims, disabled automatic learned-weight application and small-sample promotion. No claim of newly profitable signals. |
| 3 | Risk controls were connected to the manual thesis ledger rather than automatic paper losses. | Paper-account circuit breaker, open-position limit, cost-inclusive budget checks, pending-fill rechecks and serialized take/check operations. |
| 4 | Measurement overstated reliability: calibration evaluated its fitting sample; backtests used same-close fills and omitted final liquidation/initial-equity drawdown. | Disjoint calibration holdout, next-open execution, complete turnover costs, separate trade/bar statistics and explicit reporting limitations. |
| 5 | The short-horizon system runs too slowly and sometimes uses stale/ambiguous observations. A five-minute worker cannot demonstrate one-minute execution quality. | Timestamp/freshness gates, stale-chart WAIT/review, honest closed-bar chart rendering, expiry ambiguity flags. Event-driven execution remains necessary. |

## 1. What the application actually is

The actual stack is Python's `ThreadingHTTPServer`, pandas/NumPy/scikit-learn/LightGBM, SQLite, vanilla JavaScript/CSS/canvas and Three.js. It is not the example FastAPI/React/PostgreSQL stack in the request. There is no Alpaca/Binance testnet broker reconciliation. `BrokerAgent` exports tickets; the paper simulator generates internal fills.

Data flow:

1. `engine/data.py:load/quote`: REST providers and disk caches; closed OHLCV and latest quote snapshots.
2. `engine/features.py:build_features/add_market_context`: returns, volatility, trend, volume and relative-strength features.
3. `engine/model.py:walk_forward/calibrate`: purged chronological logistic/LightGBM ensemble diagnostics and current probability estimate.
4. `engine/pipeline.py:_analyze`, `engine/signals.py:trade_plan`, `engine/analyst.py:report`, `engine/mtf.py:matrix`: separate systematic, analyst and timeframe views.
5. `engine/agents/orchestrator.py:Desk`, `risk.py:ReplayAgent/SizingAgent/GateAgent`: rule setups, news/context, bootstrap replay, cost-aware sizing and risk checks.
6. `engine/agents/paper.py:PaperAgent`: account and unconstrained shadow books; pending orders, fills, stops, targets and expiry.
7. `engine/journal.py`: directional forecast outcomes. `state/paper.db` is the trade ledger; the manual thesis file is another distinct ledger. These are not interchangeable.
8. `journal.py:candidate_weights` and paper setup summaries: research feedback. `learned_weights` now returns no automatic adjustments. Descriptive agent `skills` names do not install skills or create self-improving intelligence.

Validation: Python 3.12 virtual environment using existing system packages plus the installed exchange-calendar dependency; 137 tests passed. A clean-machine installation and devcontainer build were not executed. JavaScript syntax and `git diff --check` passed. The isolated browser fixture exercised crypto, stocks, reasoning, model lab, timeframe view, paper summary, 390px mobile layout and enabled-motion local 3D. No page errors, failed responses or mobile document overflow were observed. See `browser.json`, `desktop.png`, `mobile.png`, `model-lab.png`, `paper-view.png`.

Browser data was synthetic and explicitly labeled. It is UI verification, not a live-market or profitability test. Real provider connectivity was checked separately. There is no claim that every symbol, exchange, order path or viewport was covered.

Bugs actually reproduced during this audit included missing local Three.js, mobile header overflow, CSS overriding the hero grid, synthetic quotes disagreeing with their chart because requested history lengths changed the generated path, and BLS `'-'` values raising `ValueError`. All were corrected. Ordinary provider failures remain visible instead of being labeled successful data.

## 2. Ten quant checks, exact locations, fixes and limits

### Look-ahead and timing — high impact on measurement

`features.py:build_features` uses trailing information; `model.py:walk_forward` fits preprocessing only on training data and purges labels. That is a useful foundation. However, `backtest.py:backtest_positions` previously let a close-derived signal enter at that same close. It now uses `open[t+1]` to `open[t+2]` with entry/rebalancing/exit costs. This is still an idealized open fill, not an order-book replay.

`paper.py:PaperAgent._advance` previously could inspect a full bar crossing the time limit and stamp its price at an earlier expiry. It now skips that bar for expiry execution, flags `ambiguous_expiry_bar`, and uses a later observable open/quote with its actual observation time. Such records are excluded from learning. OHLC cannot recover the exact sequence inside a bar; gap/ambiguous/VOID coverage remains a limitation. Historical closed rows were not retroactively repaired by this audit.

`journal.py:eligible_forecast` retains but excludes stale/impossible chronology from track-record learning. It requires issue time after the input bar closes, within five minutes of that close, and before the outcome closes. Of 1,576 logged predictions, 1,077 fail this conservative eligibility rule; 308 previously scored calls are excluded and 51 eligible scored calls remain. **This is not proof that 1,077 calls leaked future data:** many were simply issued too late to treat an old closing price as a tradable issue-time baseline. Nominal target timestamps label bar opens. Proper future journaling should store the actual issue-time bid/ask and exchange availability timestamp.

### Overfitting — high likely cost, not separately measurable

`model.py:walk_forward` provides model out-of-sample predictions, but `scripts/research.py`, `scripts/research_mtf.py` and `mtf.py:POLICY` selected rules using historical results already inspected. Model OOS does not erase strategy-selection bias. The simple binomial p-values and “effective n/h” correction do not control serial dependence or multiple hypothesis testing.

Implemented: chronological 70/30 calibration assessment with a horizon purge; separate fit/test counts; removed positive-sample graduation and unsupported UI/POLICY claims. `audit_evaluate.py` freezes the model configuration and compares executions on identical predictions. Still required: a frozen strategy-selection boundary, untouched future evaluation, block-bootstrap uncertainty and a recorded trial registry. There is no honest code change that manufactures a new independent holdout from reused history.

### Costs — largest directly measured loss component

`risk.py:GateAgent.check` now gates estimated net replay return, and `SizingAgent.run`, `oversight.py:AuditAgent.run` and `paper.py:_open` use compatible cost-inclusive stop risk. `pipeline.py:COST_BPS` aligns main backtests with paper assumptions: 15bps crypto, 5bps stock per side. `backtest.py` includes initial and terminal costs.

Funding, stock borrow, dividend liabilities on shorts, dynamic spread, market impact and queue effects are still missing. Older standalone research scripts use different assumptions and must not be cited as directly comparable validated results. A confidence score cannot substitute for a cost model.

### Risk management — high operational priority

`GateAgent.circuit_breaker` now reads automatic account losses via `PaperAgent.realised_pnl`; `_account_room` enforces daily/weekly realized-loss limits, open-position count, cash buffer and heat. `_open` rechecks pending entries against current limits, fill boundaries and cost-inclusive per-trade risk. Rejected fills are saved. `take/check` serialize state changes within the simulator instance.

Remaining: mark-to-market drawdown brakes, correlated/sector exposure, venue and borrow constraints, a shared cross-process risk service, idempotent external order lifecycle and gap stress tests. Stop losses are not guaranteed maximum losses. Sizing upstream still consults manual exposure; the final paper account check is authoritative for its own capital. Simulator account and personal manual positions should eventually share an explicit portfolio-risk policy.

### Signal quality — confirmed weak shadow outcomes

`agents/discovery.py:SignalAgent/TimeframeScannerAgent/BreakoutAgent` and `mtf.py` contain different rules. The daily trend plan, ML probability, analyst verdict and paper setup are not a single model. Their accuracy figures cannot be pooled as a trading win rate. Independent opposing signals can still consume risk without a portfolio-wide arbitration policy.

Implemented: no-trade/review behavior on stale features, net-cost review, news conflict review, removal of automatic promotion for unproven timeframes. The shadow book intentionally tracks rejected ideas for research; its many losses are not all losses of the constrained account. Remaining: fixed per-strategy turnover limits, conflict resolution and separately tested regime filters. A blanket reversal of all losing signals is not a justified fix.

### Market regime — present, heuristic and unvalidated

`signals.py:regime`, `macro.py:macro_snapshot/crypto_regime`, `GateAgent.exposure` contain trend/volatility/macro heuristics. Replay now records a trailing trend/volatility label in signal context, and paper plans preserve it. Legacy regimes remain `unknown`; they are never inferred from later prices.

Historical evaluation includes an explicitly separate one-unit episode ledger grouped by entry regime. That label is a descriptive split, not evidence that a new regime filter improves unseen returns. Regime-specific strategy selection still needs independent tests.

### News and geopolitics — useful context, no demonstrated alpha

`news.py:_merge/headlines/market_news` uses RSS/lexicon sentiment; optional FinBERT is sentiment classification. `analyst.py` blends it with chart and macro heuristics. It does not fact-check all articles or know whether an event was already priced in. Headline publication time differs from the time the bot first received it; macro series can be revised.

Implemented: reject undated/future/stale items, retain source links, avoid claiming scenario weights are calibrated probabilities, send conflicting headline context to review. Missing: immutable first-seen/received timestamps, entity resolution, deduplication across revisions, event surprise versus consensus, archived point-in-time macro vintages, and a news-on/news-off forward ablation. Five-minute caching and public RSS cannot support a low-latency news-trading claim.

### Data quality — confirmed provider and integration failures

`data.py` now validates finite OHLCV, rejects incomplete resampling buckets, preserves quote exchange/receipt time, and refuses stale or unknown-timestamp quotes for entries. `features.py:add_market_context` no longer repeats a previous benchmark return into missing observations. `sessions.py` centralizes XNYS holidays/early closes for stock freshness, analyst session display and paper hours. `macro.py:_bls` treats missing numeric observations as missing, not zero. The live BLS recheck returned 33 numeric observations successfully.

Still missing: a canonical instrument/venue ID, point-in-time universe with delistings, a consistent split/dividend adjustment contract across providers, complete global exchange calendars, and streaming sequence/gap reconciliation. Search returning a symbol does not guarantee analyzable or tradable data. A 130-minute timeframe is not implemented.

### Learning loop — research feedback, not autonomous intelligence

`journal.py:factor_skill/candidate_weights` computes correlations on overlapping forecasts. Previously these could alter scores without an independent challenger test. `paper.py:record` relied on small setup samples for favorable judgments. Both can chase recent noise and mix different policies.

Implemented: automatic learned weights disabled, current paper policy version and side/timeframe separation for gate feedback, ambiguous expiry rows excluded from learning, no positive small-sample graduation, no startup historical regrade. Candidate statistics remain visible for research. Still required: immutable decision/input/model versions, explicit training windows, independent champion/challenger forward books, rollback criteria and minimum independent sample/time/regime coverage. Logging a mistake does not by itself train a better model.

### Stocks/crypto and holding periods — separate execution and evaluation required

`data.py:Instrument`, `risk.py:HORIZON`, `paper.py:_horizon` and `mtf.py:TIMEFRAMES` already distinguish some data/session/horizon behavior. Crypto is continuous; stock regular sessions, gaps and corporate actions differ. A cash-market SHORT is not automatically borrowable, and crypto futures carry funding/liquidation risks absent from spot prices.

Implemented shared fixes preserve these distinctions rather than force all markets into one strategy. The architecture should share ingestion/risk/reporting infrastructure while maintaining separate strategy specifications for stock intraday, stock swing, crypto intraday and crypto swing. Long-term investment theses need fundamentals and total-return benchmarks, not just a scaled-up scalp rule. No new universal “superagent” has been established.

## 3. Measured results

The frozen ledger snapshot covers trade creation from 2026-11-11 22:46:54 UTC through 2026-11-19 20:22:44 UTC. Full metrics and asset/symbol/timeframe/regime/setup/side/policy breakdowns are in [paper.md](paper.md) and [paper.json](paper.json).

| Book | Closed | Win rate | Mean win | Mean loss | Profit factor | Expectancy/trade | Net P&L | Costs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Account | 2 | 0% | N/A | -$102.28 | 0 | -$102.28 | -$204.56 | $5.95 |
| Shadow research | 577 | 22.88% | $10.51 | -$13.22 | 0.236 | -$7.79 | -$4,495.07 | $3,416.21 |

Account realized drawdown: 2.05%. True marked portfolio drawdown is unavailable. There were also two open account trades and 50 open shadow trades, plus cancelled/VOID history. Shadow positions have no common capital allocation, so their sum is not a portfolio return. There are no closed stock paper trades in this snapshot. Paper Sharpe is **N/A**, because a regular mark-to-market equity series was not recorded. Regime metrics are unknown for legacy entries. These omissions are reported rather than replaced with invented values.

[Historical evaluation](evaluation.md) uses fixed purged walk-forward predictions on cached real histories, fingerprints inputs, compares the previous committed backtest with corrected execution, and doubles estimated costs. Six cases completed; no cases were silently substituted with synthetic prices. Daily ML Sharpe changed: BTC -0.18 → -0.34; ETH 0.42 → 0.31; SPY 0.73 → 0.53; AAPL 0.73 → 0.69. At doubled costs ETH becomes negative. Short intraday samples cover roughly eight days (30m) and six-and-a-half hours (1m); annualized metrics are suppressed as unreliable. Trend-core comparisons and one-unit trade/regime metrics are also included.

This is **model OOS, not a pristine strategy holdout**, and the comparison demonstrates measurement corrections, not improved profitability. No valid before/after live-paper claim can be made until new outcomes accumulate. The old paper fills cannot be replayed exactly without original tick/order events. Do not use the new conservative gates' low trade count as proof of success either.

## 4. Missing components, in order

1. Reliable event-time market feed, complete closed-bar reconstruction and source/freshness monitoring.
2. Regular account equity marks, full cost/funding/borrow model, and portfolio-wide risk/arbitration.
3. Frozen per-market/per-horizon strategies, explicit NO TRADE, independent forward evaluation and uncertainty.
4. Immutable decision journal with policy/model/data versions and first-seen news/macro evidence.
5. Champion/challenger learning with rollback; only then test order-flow or additional ensembles against a simpler baseline.

Adding an LSTM, more agents or a larger language model is not the first fix. The current ensemble, ATR/volatility sizing, multi-timeframe view and no-trade option already exist; their presence does not establish an edge.

## 5. Live-data reliability and proposed architecture

The current frontend polls quotes roughly every 5 seconds for crypto and 15 for stocks; background management is roughly every 5 minutes and the full desk is slower. Per-key locks and caches reduce duplicate downloads; Yahoo cooldown helps rate limits, but there is no shared exchange-level streaming sequence/reconnect state. Multiple slow calls can still delay work. The measured Cboe fallback took about 87 seconds despite a request read timeout: that timeout is not a total wall-clock deadline.

Provider results in [providers.txt](providers.txt): Binance public data, Coinbase, Binance history, Nasdaq quotes/history, FRED, Treasury, Cboe and NY Fed responded. Binance.com returned 451; Yahoo history returned 429. The initial BLS parser failure was fixed and rechecked. Availability is a point-in-time observation, not an SLA.

Recommended path:

`WebSocket adapters → append-only event store → ordered bar builder → separate strategy workers → portfolio risk service → paper-only execution adapter → immutable fills + regular equity marks → UI events`

Use exchange and receipt timestamps, heartbeat/sequence-gap detection, REST backfill before resuming, bounded jittered reconnects, per-provider rate budgets, and NO TRADE during stale/gapped feeds. Run news/macro on a slower independent path. Training belongs off the request path; publish versioned predictions to an API/SSE/WebSocket UI. Use an authenticated production service instead of exposing the development HTTP server directly. Coinbase documents why message sequencing matters in its [WebSocket feed documentation](https://docs.cdp.coinbase.com/exchange/websocket-feed/overview). Paper execution still cannot establish live fill quality; see [Alpaca's paper simulation limitations](https://docs.alpaca.markets/us/docs/paper-trading).

## 6. Product changes

Hero headline: **Research the trade. Measure the outcome.**

Subheadline: **Explore stock and crypto signals with clear reasoning, risk levels and a transparent paper journal. Every strategy stays unproven until independent testing supports it.**

Primary CTA: **Review paper performance**. Secondary: **Explore the reasoning**. Desktop uses a light two-column hero with a short evidence checklist; mobile stacks it. The intro reveals the page promptly while feeds load. The 3D module is pinned locally and disabled for reduced-motion users.

`web/index.html`, `web/styles.css`, `web/app.js`, `web/charts.js`, `web/scene3d.js`: readable entry/stop/targets, paper-only status, separate account/shadow metrics, explicit model probability rather than invented trade confidence, clear missing/stale states, closed-bar-only candles, no made-up zero change, full 0–1 calibration plot without clipping, and annualized-stat suppression for short samples. Mobile headers wrap and navigation scrolls without widening the document. README and devcontainer now match the actual stack and do not silently auto-start duplicate servers.

Remaining UX work: consolidate the systematic/analyst/agent views into one clearly labeled decision card with conflicts and invalidation; expose source age beside every news/macro input; add marked-equity performance when available; complete a screen-reader/keyboard/contrast audit. Browser smoke testing does not constitute full accessibility certification.

## Prioritized action plan

**Today — implemented:** data/timing/cost/risk/calibration fixes, research-only learning, honest reporting, mobile/hero/chart fixes, local animation dependency, unit/regression and isolated browser checks. Keep real execution off. Preserve original history; do not rewrite old rows to make the record look better.

**This week:** collect account equity marks and decision-time snapshots; unify manual/automatic portfolio exposure; add funding/borrow/spread and ambiguity coverage reporting; freeze one simple strategy per asset/horizon; add outage and duplicate-event replay tests. Replace five-minute scalp management with a dedicated paper event loop before interpreting scalp outcomes.

**This month:** evaluate genuinely new forward outcomes across distinct market conditions, compare with simple baselines, use block-bootstrap confidence intervals and account for all strategy trials. Require positive net expectancy under stressed costs with acceptable marked drawdown and sufficient independent observations. A fixed number of overlapping trades or one high win-rate week is not a release gate. No real-money enablement is included in this work.
