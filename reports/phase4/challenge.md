# Do the proposed swing weights improve spot returns?

**Keep the fixed weights.** The challenger changed just three entries in 490 paired decisions. BTC improved in the original window but still lost money. On the later data BTC made exactly the same trades and ETH missed a profitable trade. Neither later strategy remained profitable at twice the modeled cost.

## Results

Each row starts with a fresh simulated balance. Net return, maximum drawdown and annualized Sharpe use 15 basis points per side. Stress uses 30. Drawdowns use bar closes and exit marks, so intrabar losses can be larger.

| Window | Market | Weights | Trades | Gross | Net | Drawdown | Sharpe | Stress net |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Original | BTC | Fixed | 11 | −7.71% | −10.71% | −16.11% | −1.86 | −13.62% |
| Original | BTC | Proposed | 11 | −5.58% | −8.65% | −15.33% | −1.46 | −11.62% |
| Original | ETH | Both | 10 | −17.52% | −19.96% | −22.78% | −2.42 | −22.33% |
| Later | BTC | Both | 49 | +7.30% | −7.38% | −13.05% | −0.49 | −20.06% |
| Later | ETH | Fixed | 42 | +26.66% | +11.66% | −15.96% | 0.73 | −1.59% |
| Later | ETH | Proposed | 41 | +22.30% | +8.14% | −15.96% | 0.56 | −4.41% |

## Protocol and limits

The [learning trial](learning.md) supplied 200 training decisions per market. The script checks the hashes of the cached Binance four-hour histories and reproduces each training fingerprint before scoring. The BTC proposal cuts the trend weight by 10%. The ETH proposal cuts both trend and structure by 10%. Neither proposal is refitted.

The first 100 decisions per market reuse the previous test from September 21, 2025 to March 23, 2026 UTC. The remaining 145 decisions per market end December 14, 2026. This extension comes from the same historical snapshots used for other research. It cannot substitute for prospective testing.

Both portfolios buy spot with the full simulated balance when the technical swing score exceeds 0.12. Other scores leave the portfolio in cash earning zero. Every 11 bars the model scores the closing candle, waits one complete bar, enters at the following open and exits nine bars later at the open after the forecast target. Costs apply on both fills, including when a later decision also buys. Execution uses assumed proportional costs without measured spreads or impact. Sharpe uses all four-hour returns including flat periods, zero risk-free rate and 2,190 periods per year. There are no shorts, news inputs, leverage or broker orders.

The proposed minus fixed net return was +2.06 percentage points for original BTC and −3.52 for later ETH. Resampling 2,000 paired sequences of five-decision circular blocks gave descriptive 95% intervals of [0.00, +5.36] and [−13.46, 0.00] points respectively. With so few differences the intervals provide little information. Identical paths have no reported interval.

Run `python3 scripts/challenge.py` with the original cached snapshots and learning.json to regenerate [the detailed results](challenge.json). The script never updates desk weights or the journal.
