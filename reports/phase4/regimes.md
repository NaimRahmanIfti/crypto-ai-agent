# Does choosing entries by market regime help?

**Keep these rules disabled.** The BTC loss narrowed against the earlier volume rule, but ETH lost more. Both portfolios underperformed the median of 2,000 random schedules with identical trade count, holding time and fees. Neither entry type had positive average returns on either asset.

| 4h Binance spot | Trades | Win rate | Net return | Earlier volume rule | Random median | Max drawdown | Net at double cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| BTC/USDT | 37 | 24.32% | −22.73% | −36.59% | −16.89% | −24.12% | −30.87% |
| ETH/USDT | 39 | 33.33% | −37.83% | −23.42% | −19.04% | −38.65% | −44.71% |

## Rules at the decision close

1. Skip new entries if the standard deviation of 20 log returns ranks above the 75th percentile of 500 readings, or if price is below the 50-bar EMA and that EMA is below the 200-bar EMA.
2. When price exceeds the 50-bar EMA and that EMA exceeds the 200-bar EMA, require a close above the previous 20 highs.
3. Otherwise classify the trend as mixed. Use the [volume-confirmed low reclaim](README.md). Mixed averages alone do not establish a trading range.

The simulation enters at the open after one full additional bar, commits the simulated balance to one spot long at a time and holds for six bars regardless of later regime changes. Costs are 15 basis points per side or 30 under stress. The cash benchmark earns zero. No leverage, shorts, portfolio sizing or order book fills are simulated.

| Entry type | BTC trades | BTC mean net | ETH trades | ETH mean net |
|---|---:|---:|---:|---:|
| Uptrend breakout | 23 | −0.73% | 25 | −1.27% |
| Mixed reclaim | 14 | −0.62% | 14 | −1.04% |

## Limits and reproduction

The last 2,700 of 9,000 bars per asset cover September 21, 2025 through December 14, 2026 UTC. This reuses the earlier exploratory window. Random schedules match time invested but may face different risks. Only 30.5% of BTC schedules and 9% of ETH schedules returned less than the candidate. Neither comparison establishes a predictive advantage. Any revised rules need a fresh forward test.

Run `python3 scripts/regime_trial.py` from the repository root with the original cached histories and trial.json. It checks the input hashes and reproduces the earlier volume results before writing [metrics, controls and intervals](regimes.json).
