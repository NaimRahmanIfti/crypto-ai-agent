# Strategy selection review · December 17, 2026 Pacific

**Keep the two-window rule in 4h crypto shadow research. Reject stock adoption.**
No live orders or automatic promotions. This is a historical test of one
entry screen on a fixed EMA and ATR strategy. It does not measure the whole
desk, news agents, portfolio P&L or forward profitability.

| Universe | Opportunities | Control trades / net R | Filtered trades / net R | Losses avoided / wins missed | Filtered net R at double cost |
|---|---:|---:|---:|---:|---:|
| SOL XRP LINK LTC | 664 | 277 / −12.58 | 67 / +3.86 | 131 / 79 | −1.31 |
| BTC ETH | 332 | 122 / −13.35 | 14 / −0.32 | 63 / 45 | −1.29 |
| SPY QQQ MSFT AAPL | 396 | 260 / +13.08 | 105 / −13.27 | 67 / 88 | −16.90 |

One R is initial price risk per trade. Sums give every trade the same risk
and ignore portfolio constraints. On the four new symbols, win rate rose
from 41.9% to 55.2% and profit factor from 0.89 to 1.16. Randomly keeping
the same trade counts per symbol and side would average −2.98R. The paired
change averaged +0.0247R per opportunity. Its descriptive 95% moving-block
interval [−0.0411, +0.0904] includes zero. XRP deteriorated from +2.43R to
−1.97R. All four equities deteriorated. No parameter search or second pass
to select winners. The decision to continue only crypto research came
after seeing results and needs fresh validation.

## Reproduction

Run `.venv/bin/python scripts/selection_trial.py --fetch` to obtain missing
new Binance USDT snapshots. Omit the flag for local replay. The original
BTC/ETH and Nasdaq reference caches from the earlier trials are required.
The runner refuses missing or hash-mismatched evidence. See protocol.json
for the rules fixed before download, sources.json for SHA-256 hashes and
results.json for each symbol. The BTC and ETH hashes cover the full 9,000
bars before slicing. Two runs produced identical results here.

* Binance 4h candles, last 3,000 before December 18 UTC for the new markets
  and December 15 UTC for BTC/ETH. Nasdaq daily, 2,000 sessions through
  April 17, 2026. Historical stock coverage ends there by design.
* Warm up 1,000 bars. At each decision use only completed bars, then enter
  at the following open. Stop distance is twice ATR14 as a fraction of
  signal close. Target is twice risk. Gaps through stops fill at the open.
  Limits are capped. Ambiguous candles stop first. Each symbol advances
  a full holding horizon even on skips. Cross-symbol risk can overlap.
* The baseline uses the desk close bootstrap. The filter requires both
  trailing groups of non-overlapping OHLC paths to beat 1.5 times estimated
  friction. Net results charge 15 bp crypto or 5 bp stock per side on
  entry and exit. Double-cost results hold selections fixed. Fills, funding,
  borrow and capacity remain unverified. Shorts are hypothetical.
* The paper gate separately routes setups with at least 20 matching closed
  trades by default and a nonpositive mean R to review, including zero
  variance records. This safeguard has no measured profit gain. The local
  ledger had no closed paper-risk-v3 trades at review. Older policy results
  do not count toward this threshold.
* Future desk 4h crypto proposals carry a selection tag under plan.replay.
  Paper stats selection_study separates completed shadow trades by keep,
  skip and outside_control, excluding ambiguous expiries. Desk proposals
  have different entry rules from this EMA experiment. These cohorts are
  descriptive. The frozen BTC/ETH experiment remains independent.
