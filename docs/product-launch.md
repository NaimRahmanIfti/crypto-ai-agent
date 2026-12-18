# Quant Terminal | Public product plan

Decision for 15 December 2026 • Private research pilot • Zero live trading authority

## The customer and the test

Start with people who already use charts, news and a spreadsheet to review swing setups after work. The recurring problem is reconstructing what they knew when they made a decision. Offer a daily watchlist review and an automatic weekly record of what followed. The product is useful even on days when every setup says WAIT.

Interview ten people about their last three decisions. Ask them to demonstrate their workflow, including a skipped trade. Record time, tools, missing evidence and what they pay for. If fewer than five show recurring friction, revise the segment before building more agents.

Pilot hypothesis for 20 volunteers over four weeks, subject to rights and legal review. Test one authorized spot venue, BTC and ETH, 4-hour observations with daily context, long or flat simulations. Keep equities, shorts, derivatives and minute alerts out of the first cohort. With no feed license, use clearly marked synthetic walkthroughs for usability testing only.

| Question | Proposed decision rule |
|---|---|
| Can people use it? | At least 15 of 20 save or dismiss their first setup within five minutes and can explain why it might fail. |
| Is there repeat value? | At least 10 of 20 review a matured decision in week four. Count a deliberate skip equally. |
| Is there a business? | At least five opt into a paid trial at a test price of $15/month. Confirm willingness with actual renewals before scaling. |
| Is it affordable? | Subtract licenses, alerts, inference, payments, hosting and support per active subscriber. Cover fixed fees from contribution margin. At $15 revenue and assumed $5 variable cost, $1,000 monthly fixed cost requires 100 paying users before other expenses. Replace assumptions with quotes. |

## The first screen

**Review what changed before you trade.** See the evidence behind each setup and revisit how it played out. **Review my watchlist** opens changes since the last visit. Display paper mode, source, venue, last closed bar, received time and feed status beside the chart.

Example copy for a synthetic replay — ETH · 4h · WAIT. Price closed back below the prior high. Volume was 1.2 times its usual level, below the 1.5 review rule. No verified news is available. Recheck after the next close. Show the prior boundary and the candle extreme separately. Let the user save, skip with a reason, or set a review reminder. Never show an uncalibrated confidence percentage. The weekly report compares the frozen thesis, counterargument, costs and eventual outcome. Report skipped setups as counterfactuals in a separate table.

## Build in dependency order

1. **Before inviting anyone.** Obtain written permission per source for collection, display, storage, derived alerts, model use, attribution and geography. Check Yahoo, Binance, equity feeds and news separately. Check local counsel on paid research, personalized recommendations, marketing and account control for the intended audience. US starting points include [Nasdaq agreements](https://www.nasdaqtrader.com/Micro.aspx?id=OptionsAgreements) and [SEC robo-adviser guidance](https://www.sec.gov/news/press-release/2017-52). Neither grants product rights. Restrict the rollout to approved jurisdictions.
2. **Isolate users.** Replace server.py's global DESK for private state. Derive owner from authenticated session. Use managed PostgreSQL with tenant-scoped keys, row policies, and enforced membership on requests, jobs, exports and subscriptions. Share only entitled market observations. Require two-user denial tests on every private read and mutation. Test session revocation, deletion, backup restoration, CSRF protection and rate limits. Disable paper autostart by default in deployment. Keep broker credentials out of this service.
3. **Separate ingestion from requests.** Keep one Python codebase with web and worker processes. Use a managed HTTPS endpoint, durable PostgreSQL job table with leases, bounded retry and deduplication, and read-only snapshots for the UI. Ingest once per provider, instrument and interval. Backfill gaps on reconnect, limit retries with jitter, detect revised candles and keep original versions. For 4h bars scheduled pulls suffice. Stream quotes only when licensed and necessary. Push changes to clients over server-sent events with polling fallback.
4. **Constrain agents.** Deterministic code computes levels, ratios, costs and risk. Store source IDs, event, first-seen and decision times, finality, missing inputs, feature version and expiry. Treat news as untrusted text. Deduplicate syndication, retain corrections, link sources, and prohibit tools or order authority in summarization. A deterministic policy validates each explanation against the numeric record and returns WAIT on stale, conflicting or incomplete required evidence. If optional news fails, mark it unknown. Send one alert per state change. Do not equate correlated technical votes with independent evidence.
5. **Test operations.** Simulate an outage, a replayed job, a correction, a lost session and a database restore. Block rollout on cross-account leakage, duplicate fills or actionable stale cards. Pilot targets at 50 concurrent readers are p95 cached API latency under 500 ms and 99% of finalized cards ready within two minutes of bar close. Measure lag, failures, queue age, provider quotas and cost per active user. Fail closed when freshness expires. These targets have not been measured.

## Research decision

The [November ledger](../reports/audit/paper.md) contains 577 closed shadow simulations with a 22.88% win rate, profit factor 0.24 and net loss of $4,495.07. Adding back $3,416.21 of modeled costs still leaves a $1,078.86 loss. Two account closes lost $204.56. Keep these books separate. Neither establishes the new agents' effect.

Freeze the current rules, the review filter, the universe, holding period and cost assumptions before collecting new outcomes. Use the same eligible timestamps for baseline, filter and passive exposure. Use finalized inputs known by decision time and the next executable price with latency, fees, spread and slippage. Record skipped periods as cash for portfolio returns. Purge overlapping labels across training and evaluation boundaries. Compare net returns at matched risk, turnover, drawdown and coverage by regime. Use time-block resampling across correlated assets for the paired difference. Set sample size from a minimum useful effect and dependence estimate before looking at results. Reserve a final untouched period. Inconclusive results keep the feature in research.

Classify errors as data, explanation, execution or strategy issues. Review weekly. Train candidates offline, version them, and require independent forward paper evaluation and human approval before promotion. A losing trade alone never changes a production weight.

## Execution remains a separate decision

Even positive research results would require a separate legal, broker, security and operational review. Start with read-only imports. Before any future order capability require revocable delegated access without withdrawals, per-account exposure and daily loss caps, stale-feed and reconciliation locks, idempotent client order IDs, partial-fill handling, broker reconciliation before retry, independent emergency stop, incident drills and explicit opt-in. No live execution is approved here.
