# Paper ledger audit

Generated: 2026-11-20T02:43:30.453569+00:00

| Book | Closed | Win rate | Avg win | Avg loss | PF | Expectancy | Net P&L | Costs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| account | 2 | 0.00% | N/A | -102.28 | 0.00 | -102.28 | -204.56 | 5.95 |
| shadow | 577 | 22.88% | 10.51 | -13.22 | 0.24 | -7.79 | -4,495.07 | 3,416.21 |

## Breakdown (net dollars)

| Book | Dimension | Value | Closed | P&L | Costs |
|---|---|---|---:|---:|---:|
| account | asset | crypto | 2 | -204.56 | 5.95 |
| account | asset | stock | 0 | 0.00 | 0.00 |
| account | symbol | ETH | 2 | -204.56 | 5.95 |
| account | symbol | FERG | 0 | 0.00 | 0.00 |
| account | symbol | TSLA | 0 | 0.00 | 0.00 |
| account | timeframe | 1d | 2 | -204.56 | 5.95 |
| account | regime | unknown | 2 | -204.56 | 5.95 |
| account | setup | earnings_drift | 0 | 0.00 | 0.00 |
| account | setup | oversold | 1 | -105.97 | 2.93 |
| account | setup | oversold_bounce | 1 | -98.59 | 3.02 |
| account | setup | reclaim_ma20 | 0 | 0.00 | 0.00 |
| account | side | LONG | 2 | -204.56 | 5.95 |
| account | policy_version | unknown | 2 | -204.56 | 5.95 |
| shadow | asset | crypto | 577 | -4,495.07 | 3,416.21 |
| shadow | asset | stock | 0 | 0.00 | 0.00 |
| shadow | symbol | ADA | 43 | -359.14 | 249.85 |
| shadow | symbol | AVAX | 53 | -308.56 | 317.45 |
| shadow | symbol | BNB | 75 | -666.93 | 445.40 |
| shadow | symbol | BTC | 61 | -830.24 | 358.05 |
| shadow | symbol | DOGE | 58 | -423.14 | 347.59 |
| shadow | symbol | ETH | 63 | -482.23 | 367.97 |
| shadow | symbol | JPM | 0 | 0.00 | 0.00 |
| shadow | symbol | LINK | 49 | -383.73 | 293.66 |
| shadow | symbol | LTC | 47 | -167.56 | 280.80 |
| shadow | symbol | NVDA | 0 | 0.00 | 0.00 |
| shadow | symbol | SOL | 58 | -630.63 | 337.74 |
| shadow | symbol | SPY | 0 | 0.00 | 0.00 |
| shadow | symbol | XRP | 70 | -242.91 | 417.70 |
| shadow | timeframe | 15m | 74 | -683.92 | 442.93 |
| shadow | timeframe | 1d | 15 | -760.84 | 45.86 |
| shadow | timeframe | 1h | 34 | -398.03 | 204.84 |
| shadow | timeframe | 1m | 171 | -1,014.33 | 1,025.27 |
| shadow | timeframe | 30m | 25 | -45.20 | 151.17 |
| shadow | timeframe | 3m | 134 | -795.12 | 802.90 |
| shadow | timeframe | 4h | 1 | 83.00 | 5.86 |
| shadow | timeframe | 5m | 123 | -880.63 | 737.38 |
| shadow | regime | unknown | 577 | -4,495.07 | 3,416.21 |
| shadow | setup | bear_flag | 0 | 0.00 | 0.00 |
| shadow | setup | breakdown_15m | 7 | -103.87 | 42.06 |
| shadow | setup | breakdown_1m | 31 | -182.04 | 185.23 |
| shadow | setup | breakdown_20d | 0 | 0.00 | 0.00 |
| shadow | setup | breakdown_3m | 33 | -210.93 | 197.45 |
| shadow | setup | breakdown_4h | 0 | 0.00 | 0.00 |
| shadow | setup | breakdown_5m | 20 | -161.39 | 119.59 |
| shadow | setup | breakout_15m | 4 | -43.63 | 23.95 |
| shadow | setup | breakout_1m | 22 | -153.50 | 132.00 |
| shadow | setup | breakout_3m | 20 | -221.02 | 119.95 |
| shadow | setup | breakout_5m | 5 | -66.76 | 29.94 |
| shadow | setup | fade_1m | 18 | -91.79 | 107.96 |
| shadow | setup | fade_3m | 4 | 0.65 | 24.10 |
| shadow | setup | fade_5m | 2 | -20.77 | 11.97 |
| shadow | setup | oversold | 15 | -760.84 | 45.86 |
| shadow | setup | oversold_bounce | 0 | 0.00 | 0.00 |
| shadow | setup | pullback_15m | 63 | -536.42 | 376.92 |
| shadow | setup | pullback_1m | 100 | -587.00 | 600.08 |
| shadow | setup | pullback_3m | 77 | -363.82 | 461.40 |
| shadow | setup | pullback_4h | 1 | 83.00 | 5.86 |
| shadow | setup | pullback_5m | 96 | -631.71 | 575.88 |
| shadow | setup | reversal_1h | 34 | -398.03 | 204.84 |
| shadow | setup | reversal_30m | 25 | -45.20 | 151.17 |
| shadow | side | LONG | 326 | -3,256.31 | 1,913.55 |
| shadow | side | SHORT | 251 | -1,238.76 | 1,502.66 |
| shadow | policy_version | unknown | 577 | -4,495.07 | 3,416.21 |

## Interpretation

- Closed-trade P&L after modeled costs; not a broker reconciliation.
- Drawdown is realized-only; open-position risk is omitted.
- Shadow trades have no shared capital constraint: their sum is not a portfolio return.
- Legacy regime and policy version remain unknown; never inferred using later data.
- Missing-data VOID trades remain visible and are excluded from P&L, creating coverage risk.
- Funding, borrow, dividends, queue position and actual bid/ask are not recorded.

Sharpe is unavailable without portfolio equity marks. Unknown is not zero.

Journal chronology: `{"logged": 1576, "after_nominal_target_open": 240, "ineligible_chronology": 1077, "ineligible_scored": 308, "eligible_scored": 51}`
Nominal target timestamps label bar opens. Eligibility also checks actual close/availability and entry-data staleness.
