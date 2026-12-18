---
name: volume-check
description: Assess market volume quality and price confirmation for stock or crypto charts. Use for relative-volume checks, breakout confirmation, missing volume or volume-based trading reasoning.
---

Check the venue, units, timestamp, interval and completed candle before calculating anything.
Use engine/market_evidence.py as the application reference: latest volume divided by the mean of the previous 20 bars, excluding the latest bar.
Reject negative, nonfinite or absent volumes and zero baselines. Never substitute zero for missing data.
Report the actual ratio and window. A ratio >=1.5 is a configurable research convention, not a probability of success.
For intraday comparisons disclose that simple bar averages do not normalize opening/closing activity; prefer same-time-of-session baselines before drawing strong conclusions.
Keep base-asset, quote-currency and share volumes distinct. Do not sum across venues without provenance and deduplication.
Volume does not identify aggressor side or establish execution liquidity. Missing order-flow inputs remain unknown.
Combine price evidence with dated news context; do not infer that a headline caused a price move merely because they coincided.
Output: volume availability, ratio, baseline, units/venue, price agreement, caveats and WAIT/REVIEW.

Explicitly state that candles alone cannot identify triggered stops, aggressor side or executable depth. Verify range extremes across the entire reference window.
For an unfinished bar report confirmed relative volume as unavailable. Keep any provisional reading separate.
