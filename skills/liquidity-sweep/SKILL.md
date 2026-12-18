---
name: liquidity-sweep
description: Review stock or crypto liquidity-sweep hypotheses using timestamped closed candles. Use for stop-run, range-reclaim and sweep analysis, including requests to explain why a setup should wait.
---

Use engine/market_evidence.py LiquidityVolumeAgent as the reproducible application implementation.
Check provider, venue, interval, exchange timestamps, closed-bar status, freshness and OHLC validity first.
Compare the latest closed candle with the preceding 20 candles, excluding the current candle from the reference range.
A low breach followed by a close back above the prior low is a bullish research hypothesis; the high-side inverse is bearish. Both-side breaches are ambiguous: WAIT.
Require usable volume and disclose its comparison window. The 1.5x threshold is a research parameter, not a proven edge.
State reference levels, observed breach, close, volume ratio, invalidation and data limitations. Distinguish observations from interpretation.
Do not claim candles prove stop orders, manipulation, institutional intent or order-book liquidity. Request timestamped spread/depth data for execution-liquidity conclusions.
Never route these hypotheses directly to real orders or promote them from a small sample. Validate after costs on chronological unseen data by asset and timeframe.
Output: status (WAIT or REVIEW), evidence, counter-evidence, invalidation, source/as-of, missing inputs and next check.

Explicitly state that candles alone cannot identify triggered stops, aggressor side or executable depth. Verify range extremes across the entire reference window.
For a one-sided sweep, report the event low or high as the application invalidation level even while waiting. Label a close back through the prior boundary separately as early failure of the reclaim.
