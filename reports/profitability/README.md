# Profitability validation • December 17, 2026 Pacific time

**Decision — keep the proposed weights offline.** Neither the historical test nor the forward ledger establishes a profitable trading edge. No settings, training weights, frozen registrations or broker permissions changed.

## Costs and exposure

Each row represents one standalone historical simulation. Percentages are compounded returns across sequential opportunities, with full notional on a LONG and zero interest while in cash. The proposed weights only apply to crypto. Buy-and-hold uses the same start and end opens with one round trip at the base rate.

| Series | Opportunities | Fixed trades | Fixed gross | Fixed net | Proposed net | Fixed double costs | Buy and hold net |
|---|---:|---:|---:|---:|---:|---:|---:|
| BTC first | 100 | 11 | −9.19% | −12.15% | −9.61% | −15.03% | −41.16% |
| ETH first | 100 | 10 | −20.50% | −22.88% | −22.88% | −25.20% | −54.56% |
| BTC extension | 145 | 49 | +4.32% | −9.96% | −9.96% | −22.32% | −32.71% |
| ETH extension | 145 | 42 | +17.32% | +3.43% | +0.41% | −8.85% | −31.31% |
| SPY | 100 | 68 | +42.51% | +33.16% | — | +24.41% | +52.04% |
| QQQ | 100 | 66 | +55.80% | +45.88% | — | +36.57% | +62.94% |
| MSFT | 100 | 56 | +8.43% | +2.53% | — | −3.06% | +26.72% |
| AAPL | 100 | 59 | −14.87% | −19.76% | — | −24.37% | +67.38% |

The proposed BTC change altered two entries in the first window. ETH skipped one profitable entry in the extension. The other 487 crypto decisions were unchanged. Every descriptive 95% moving-block interval for the paired difference included zero. In every window the fixed strategy's mean return per opportunity fell below the 97.5th percentile of its matched random control. A positive absolute result alone gives little evidence for a timing advantage.

### Method and limits

- The BTC/USDT and ETH/USDT snapshots contain 9,000 four-hour Binance spot bars each. The original 200 chronological training observations reproduce both stored proposal fingerprints. The first 100 later windows run from September 21, 2025 to March 23, 2026. The following 145 end December 14, 2026. Earlier research inspected these histories. They are later than training but cannot serve as a fresh prospective holdout.
- The four Nasdaq series use 2,000 daily sessions each. Live refresh timed out. Archived SPY lacked April 20, 2026, so all four tests use the same earlier continuous window ending April 17, 2026, with first entry November 29, 2021. No missing bars were filled. Returns use provider prices without dividends. The four instruments were chosen in advance for this replay and cannot represent all stocks.
- The desk scores technical data through the decision close. No historical news, macro or ML edge is assumed. A swing score above 0.12 selects LONG. The next bar open is the entry reference and the open ten bars later is the exit. Decisions are eleven bars apart. Instant availability at the next open can be optimistic, especially for crypto. These are price proxies, without stop/target orders or actual fills.
- Base costs per side are 15 basis points for crypto and 5 for stocks, charged on both entry and exit notional. Zero and double costs are sensitivity checks. The control uses 5,000 deterministic random allocations with the exact same count of trades per instrument, window and joint trend/volatility regime, with identical holding lengths. The comparison uses mean net return per opportunity including cash. It is descriptive and does not correct for strategy selection. Results are correlated across instruments.
- [Machine-readable replay](replay.json) includes conditional win rates, average wins and losses, profit factor, expectancy, exit-only drawdown, regime breakdown and matched controls. Intratrade drawdown and annualized portfolio Sharpe require portfolio marks. Do not combine these independent curves into account P&L.

## Forward monitoring

The [frozen evaluation protocol](protocol.json) starts at slot 2, after the two already observed slots. The local observation audit reads the original ledger without altering it. The first two markets' initial exits were processed approximately 78 minutes after their targets. The allowed window was five minutes. Both remain excluded. The second pair in each market is pending until approximately December 19, 2026 at 16:30 UTC. Every observed action was NO TRADE.

All four original quote events matched Binance aggregate trade time, price and trade ID range. Two separate history checks reproduced the original 2,000-bar hashes. The first eligible aggregate trade after the decision was recorded is a separate price reference. It cannot demonstrate actual order latency, available size or fill price. Exchange event timestamps are distinct from local receipt times. This is the same exchange, with no independent third-party clock attestation. Historical exchange retrieval never rescues an excluded or overdue original outcome.

The new comparison uses only paired, timely, verified outcomes from 300 slots per market. At 44 hours per slot that is about 550 days of scheduled observations. Keep missing or revised slots visible. Incomplete coverage disqualifies a complete-window claim. The original trial's exclusions still block its coverage. No automatic promotion is possible. A healthy heartbeat alone does not establish uninterrupted collection. Investigate host uptime and network availability around missing windows before relying on this local schedule.

## Reproduction

Run from the project root with the project Python environment and original private caches.

```sh
python scripts/collect_forward.py --check
python scripts/collect_forward.py --health
python scripts/forward_report.py
python scripts/profit_replay.py
python scripts/verify_observations.py --refresh
python scripts/test_full.py
```

The observation refresh contacts the public [Binance spot market data endpoints](https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints). Repeated checks create separate local files under `.cache/validation-review/observations`. Run without the refresh flag to use local evidence only. This is an on-demand audit. The existing collector continues on its own schedule. Retain the local audit files alongside protected backups. They are not tamper-proof. A provider failure must be investigated before trusting an older report. The scripts neither load broker credentials nor submit orders.
