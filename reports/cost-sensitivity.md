# November 2026 paper audit · Cost sensitivity

**Neither book breaks even at zero cost.** The shadow book loses $1,078.86 before costs. Modeled costs add $3,416.21, bringing the loss to $4,495.07. The account has only two closed trades.

Source [paper.json](audit/paper.json), captured 2026-11-20T02:43:30.453569+00:00. Ledger creation dates span 2026-11-11 through 2026-11-19 UTC, a partial month.

Input SHA-256 `20e72e7ca26f2726f1cb84bdcc2f24e9b3c5722421270b0753fa3bea268ec7f0`

## Closed trades by book

All amounts are USD. Each column scales the recorded total modeled cost while holding trades, fills and sizes fixed. Net = gross − multiplier × cost. 0% gives gross P&L and 100% reproduces audited net P&L. The audit reports cents. Scenario amounts round to the nearest cent with ties to even.

| Book | Closed | Cost | 0% | 25% | 50% | 75% | 100% | 125% | 150% | 200% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| account | 2 | 5.95 | -198.61 | -200.10 | -201.58 | -203.07 | -204.56 | -206.05 | -207.54 | -210.51 |
| shadow | 577 | 3,416.21 | -1,078.86 | -1,932.91 | -2,786.96 | -3,641.02 | -4,495.07 | -5,349.12 | -6,203.18 | -7,911.28 |

## Break-even by book and shadow subgroup

The break-even cost is gross P&L divided by modeled cost, expressed as a percentage of that cost. A cut is the reduction from 100% needed to reach zero. Above 100%, the sample could absorb more cost. Negative gross makes break-even impossible at any nonnegative cost. The last column shows the additional gross profit needed per close at current costs, floored at zero.

| Sample | Closed | Gross | Cost | Net at 50% | Net at 100% | Net/close at 100% | Break-even cost | Gap/close |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| account | 2 | -198.61 | 5.95 | -201.58 | -204.56 | -102.28 | Impossible | 102.28 |
| shadow | 577 | -1,078.86 | 3,416.21 | -2,786.96 | -4,495.07 | -7.79 | Impossible | 7.79 |
| shadow 1m | 171 | 10.94 | 1,025.27 | -501.70 | -1,014.33 | -5.93 | 1.07% (cut 98.93%) | 5.93 |
| shadow 3m | 134 | 7.78 | 802.90 | -393.67 | -795.12 | -5.93 | 0.97% (cut 99.03%) | 5.93 |
| shadow 5m | 123 | -143.25 | 737.38 | -511.94 | -880.63 | -7.16 | Impossible | 7.16 |
| shadow 15m | 74 | -240.99 | 442.93 | -462.46 | -683.92 | -9.24 | Impossible | 9.24 |
| shadow 30m | 25 | 105.97 | 151.17 | 30.38 | -45.20 | -1.81 | 70.10% (cut 29.90%) | 1.81 |
| shadow 1h | 34 | -193.19 | 204.84 | -295.61 | -398.03 | -11.71 | Impossible | 11.71 |
| shadow 4h | 1 | 88.86 | 5.86 | 85.93 | 83.00 | 83.00 | 1516.38% | 0.00 |
| shadow 1d | 15 | -714.98 | 45.86 | -737.91 | -760.84 | -50.72 | Impossible | 50.72 |
| shadow LONG | 326 | -1,342.76 | 1,913.55 | -2,299.54 | -3,256.31 | -9.99 | Impossible | 9.99 |
| shadow SHORT | 251 | 263.90 | 1,502.66 | -487.43 | -1,238.76 | -4.94 | 17.56% (cut 82.44%) | 4.94 |

The 1m and 3m samples would need roughly 99% cost cuts. The 30m sample turns positive at half cost, but covers only 25 closes. The 4h result comes from a single trade. These comparisons cannot establish a durable edge.

## Limits

- Excluded records include 2 open account trades and 50 open, 2 cancelled and 9 void shadow trades. No open positions are marked to market.
- Timeframe and side regroup the same shadow trades. Do not add those rows or pool the books. Overlapping trades may be dependent.
- This is arithmetic on aggregates. There is no fill replay, fee/slippage split or traded notional for a basis-point threshold. Scenario win rates, profit factors, drawdowns and confidence intervals cannot be reconstructed reliably.
- Missing data caused void trades, which may bias coverage. Legacy regime and policy versions are unknown.
- Shadow trades have no shared capital constraint. Their sum is not a portfolio return.
- Paper costs have no broker reconciliation. The audit lacks funding, borrow, dividends, queue position and actual bid/ask data.

Regenerate from the repository root with `python3 -B scripts/cost_sensitivity.py > reports/cost-sensitivity.md`.
