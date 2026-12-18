# Phase 3 · Market data reliability

## What reaches the dashboard

A connected socket alone does not establish quote freshness. The stream hub checks event time, source activity, price, quote spread and ordering. The feed panel shows message age, the latest event-to-receipt delay, reconnect count, rejected messages and detected gaps. Delay includes clock differences. A closed market or a quiet symbol can legitimately have no recent sale.

The public Coinbase ticker and optional Alpaca stream reconnect with bounded backoff. A disconnected feed or an unresolved Coinbase trade-ID gap takes the quote out of service. The request path tries Coinbase REST for same-venue reconciliation before ordinary fallback. A Binance quote can provide a separate price and cannot repair Coinbase continuity. Coinbase prices are in USD while Binance's primary spot quotes are in USDT. Do not infer a cross-venue fill from either. Reconciliation restores quote eligibility only. It cannot reconstruct missing tick history.

Historical bars are separately fetched from REST providers. Identical duplicates collapse and conflicting duplicates reject the source. The validator checks grid alignment, OHLCV, the latest close, and continuous history. For a gap the older prefix is discarded. Fewer than 300 remaining bars or an outdated latest candle triggers another provider. If none qualify, the request fails. No forward filling. Crypto uses a continuous grid. US equities use the XNYS regular-session calendar, including holidays and shortened sessions. This is unsuitable for other exchanges. The number of usable bars may vary across symbols and providers.

## Reproduction and evidence

Run `.venv/bin/python scripts/feed_replay.py` to regenerate the [offline replay](../reports/phase3/replay.json). It exercises 16 synthetic events. The 50-client benchmark reads an in-process cache with frozen quotes. It excludes HTTP, network delay, updates, model inference and user authentication. Do not use its throughput as a public capacity estimate.

On 15 December 2026 the short live read-only check returned BTC spot from Binance and AAPL from Nasdaq plus 350 closed bars each (BTC 1m and AAPL daily). Coinbase delivered a fresh BTC WebSocket quote with one observed event delay around 79 ms. The separate diagnostics returned HTTP 451 on api.binance.com and HTTP 429 on Yahoo history. Binance's public data endpoint and Nasdaq history responded. No Alpaca credentials or paid feed were used. This sample does not establish uptime, provider rights or a stock intraday fallback during Yahoo outages.

[Browser results](../reports/phase3/browser/browser.json) use synthetic snapshots in Chrome. Before public rollout, test sustained concurrent writes and authenticated clients, long outages and delayed feeds, establish provider permissions and verify stock streaming with an entitled test account.
