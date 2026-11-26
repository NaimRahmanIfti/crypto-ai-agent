# Matched historical evaluation

**Model out of sample; strategy selection is not independently held out.**

Purged walk-forward, fixed defaults, long/flat ML; no benchmark features; identical predictions in both executions.

| Asset | TF | Test bars | Accuracy | Base | Old Sharpe | Corrected Sharpe | Double-cost Sharpe | Corrected return | Max DD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BTC | 1d | 1062 | 50.5% | 50.5% | -0.18 | -0.34 | -0.80 | -24.5% | -37.0% |
| ETH | 1d | 1062 | 52.5% | 50.8% | 0.42 | 0.31 | -0.04 | 14.9% | -36.4% |
| SPY | 1d | 1062 | 48.3% | 54.3% | 0.73 | 0.53 | 0.19 | 19.6% | -9.0% |
| AAPL | 1d | 1062 | 50.8% | 53.3% | 0.73 | 0.69 | 0.49 | 31.9% | -11.3% |
| BTC | 30m | 387 | 49.9% | 55.0% | N/A (<3 months) | N/A (<3 months) | N/A (<3 months) | -17.8% | -17.8% |
| BTC | 1m | 387 | 50.9% | 53.0% | N/A (<3 months) | N/A (<3 months) | N/A (<3 months) | -12.9% | -12.9% |

## Trend core on the same held-out timestamps

| Asset | TF | Previous Sharpe | Corrected Sharpe | Corrected return |
|---|---|---:|---:|---:|
| BTC | 1d | 0.72 | 0.66 | 43.1% |
| ETH | 1d | 0.64 | 0.60 | 35.8% |
| SPY | 1d | 0.83 | 0.81 | 32.2% |
| AAPL | 1d | 0.41 | 0.33 | 13.7% |
| BTC | 30m | N/A (<3 months) | N/A (<3 months) | -4.5% |
| BTC | 1m | N/A (<3 months) | N/A (<3 months) | -2.9% |

## Separate one-unit trade ledger

One unit per long episode, after costs. These are not the volatility-sized portfolio above. Regime is observed at entry; unknown historical paper regimes are not reconstructed.

| Asset | TF | Entry regime | Trades | Win rate | Avg win $ | Avg loss $ | PF | Expectancy $ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| BTC | 1d | all | 150 | 51.33% | 2081.09 | -2314.77 | 0.95 | -58.22 |
| BTC | 1d | other | 80 | 60.00% | 1898.78 | -2896.20 | 0.98 | -19.21 |
| BTC | 1d | uptrend | 70 | 41.43% | 2382.86 | -1860.96 | 0.91 | -102.81 |
| ETH | 1d | all | 146 | 54.79% | 129.84 | -146.73 | 1.07 | 4.81 |
| ETH | 1d | other | 104 | 55.77% | 108.89 | -144.17 | 0.95 | -3.04 |
| ETH | 1d | uptrend | 42 | 52.38% | 185.07 | -152.62 | 1.33 | 24.27 |
| SPY | 1d | all | 137 | 46.72% | 7.84 | -6.47 | 1.06 | 0.21 |
| SPY | 1d | other | 50 | 44.00% | 12.11 | -7.29 | 1.31 | 1.25 |
| SPY | 1d | uptrend | 87 | 48.28% | 5.60 | -5.96 | 0.88 | -0.38 |
| AAPL | 1d | all | 148 | 56.08% | 4.73 | -4.68 | 1.29 | 0.60 |
| AAPL | 1d | other | 67 | 59.70% | 5.56 | -3.15 | 2.61 | 2.05 |
| AAPL | 1d | uptrend | 81 | 53.09% | 3.96 | -5.76 | 0.78 | -0.60 |
| BTC | 30m | all | 43 | 13.95% | 293.70 | -551.33 | 0.09 | -433.42 |
| BTC | 30m | other | 43 | 13.95% | 293.70 | -551.33 | 0.09 | -433.42 |
| BTC | 1m | all | 54 | 0.00% | N/A | -181.43 | 0.00 | -181.43 |
| BTC | 1m | other | 31 | 0.00% | N/A | -180.76 | 0.00 | -180.76 |
| BTC | 1m | uptrend | 23 | 0.00% | N/A | -182.32 | 0.00 | -182.32 |

## Limitations

- Previously researched historical sample, not a pristine strategy holdout.
- Next-open assumes a fill at that open plus costs; no queue, impact, borrow or funding.
- Unit trade ledger uses one unit per episode; strategy equity uses fractional volatility sizing. Different portfolios, explicitly labelled.
- Annualized statistics for less than three months are hidden in the report; raw diagnostic values remain in JSON and are not reliable estimates.
- Historical paper outcomes cannot be rerun accurately without original ticks/order events.

Skipped: []
