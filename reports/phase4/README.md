# Phase 4 · Should relative volume authorize an entry?

**Decision — keep the filter in research.** Both filtered portfolios lost money. The lower losses also came with less time invested. This comparison cannot isolate a forecasting advantage from reduced exposure.

## Historical experiment

The fixed sample contains 9,000 four-hour bars per asset from Binance spot, from 6 November 2022 through 14 December 2026 UTC. The final 2,700 bars per asset begin on 21 September 2025. Earlier observations supply rolling history. No parameters were fitted or optimized. This retrospective comparison does not qualify as untouched prospective evidence.

The baseline requires a low breach and reclaim against the previous 20 bars, excluding ambiguous simultaneous reclaims. The challenger adds a minimum of 1.5 times the preceding 20-bar mean volume. Both are long or cash. Each entry uses the open after one extra complete bar of latency, exits six bars later, and uses the full simulated balance with no leverage. Each portfolio independently skips overlapping trades. Both pay 15 basis points per side in the main test and 30 in the stress test. The model uses a proportional cost assumption. It does not simulate the bid/ask book, execution impact or actual user portfolio sizing.

| Asset | Baseline return | Filtered return | Filtered trades | Win rate | Max drawdown | Sharpe | Filtered at double cost | Passive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BTC/USDT | −50.72% | −36.59% | 66 | 33.33% | −43.11% | −1.77 | −48.00% | −60.58% |
| ETH/USDT | −48.76% | −23.42% | 59 | 49.15% | −34.57% | −0.74 | −35.87% | −69.19% |

| Filtered trade statistics | Mean win | Mean loss | Mean return per trade | Profit factor |
|---|---:|---:|---:|---:|
| BTC/USDT | +2.17% | −2.04% | −0.64% | 0.53 |
| ETH/USDT | +2.21% | −2.88% | −0.38% | 0.74 |

Profit factor here divides summed positive trade returns by the absolute sum of negative trade returns, weighting each trade equally. Both ratios are below one.

Cash returned 0% by assumption. The paired difference in cumulative returns was +14.13 percentage points for BTC (95% interval −3.50 to +34.34) and +25.34 points for ETH (+5.17 to +50.94). These percentile intervals use 2,000 paired circular bootstrap draws of 12-bar blocks, including cash time. They may miss longer dependence, regime shifts and selection effects. They measure relative differences, not the chance a future trade will win.

## Reproduce

Run `.venv/bin/python scripts/evidence_trial.py --fetch` to download missing public histories and compute [the full results](trial.json). Without the flag the script only uses local files. The snapshot is in the ignored cache. Check the recorded SHA-256 digests before comparing a later download. Provider revisions can change those digests.

This trial tests the price-and-volume rule alone. It makes no claim about the entire agent ensemble, stocks, leveraged strategies or the user's account. Next, freeze a new evaluation period and compare against matched exposure before promoting any policy. Preserve waiting decisions, failed observations and costs in that trial.

## Regime experiment

[View the rules, results and decision](regimes.md). Both assets underperformed matched random entries.

[Calibration audit and forward checks](calibration.md) compare model confidence with observed outcomes and the historical up rate.

[Controlled learning](learning.md) tests bounded swing factor changes against later outcomes. Active weights remain fixed.

[Champion–challenger comparison](challenge.md) measures the effect of the proposed weights on spot returns after costs.
