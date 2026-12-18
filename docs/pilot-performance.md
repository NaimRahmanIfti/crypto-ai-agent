# Private pilot performance

Run `python scripts/load_pilot.py` from the checkout with the project dependencies installed. No target URL is accepted. The benchmark creates a temporary SQLite installation, binds an ephemeral loopback port and signs in 48 separate accounts. It excludes account creation and sign-in from timings. It checks session identity, private paper settings, quote values, response status and analysis bar count. Any failed stage results in a nonzero exit.

## Local measurements, December 16, 2026

Each client makes four sequential passes through session, BTC quote, BTC analysis, paper dashboard, evaluation report and SPY quote. Each stage starts with a synchronized burst. The client and server share a machine. Each run starts cold and keeps caches across stages. Values below compare the original run to the final run, with 1,944 successful HTTP responses each. Percentiles use nearest rank in milliseconds.

| Clients | Requests | Successful requests/s before → after | Median before → after | p95 before → after | p99 before → after |
|---:|---:|---:|---:|---:|---:|
| 1 | 24 | 61.5 → 63.3 | 1.39 → 0.76 | 48.46 → 44.22 | 267.73 → 265.56 |
| 8 | 192 | 965.5 → 1,206.4 | 6.60 → 5.08 | 17.30 → 14.13 | 35.33 → 20.76 |
| 24 | 576 | 936.9 → 1,236.2 | 20.12 → 15.96 | 49.78 → 36.71 | 108.64 → 52.39 |
| 48 | 1,152 | 924.8 → 1,190.3 | 30.72 → 33.70 | 75.03 → 73.34 | 373.30 → 103.11 |

At 48 clients, session p95 improved from 375.13 to 39.33 ms. Paper p95 increased from 99.36 to 107.41 ms and report p95 from 54.18 to 62.83 ms. The first cold paper request still took about 266 ms. The primary improvement was shorter waits at the slow end. Individual runs vary.

The additional worker stage used the actual SQLite scheduling, leasing, permission, workspace dispatch and completion paths. A simulated 10 ms scan replaced strategy execution. All 48 jobs completed. The p95 time from scheduling to scan start was 1.481 seconds. The simultaneous 1,152 HTTP requests all succeeded at 1,167.8/s with p95 of 72.21 ms.

## Interpretation

This short, closed-loop test measures repeated dashboard reads on empty paper ledgers. The provider fixture sleeps 20 ms per outbound call. The model fixture sleeps 40 ms and returns 500 synthetic bars. Cache reuse reduced 648 quote requests to three fixture calls before and two after, and 324 analysis requests to one computation in both runs. The extra baseline BTC fetch followed cache expiry. The results do not establish capacity with unique symbols, paid feeds, TLS, large histories, remote databases or full model computations. No live strategy was evaluated.

## Operating limits

- QUANT_HTTP_WORKERS defaults to 64 per process, capped at 96. The TCP listen backlog is 128. Excess accepted connections receive HTTP 503 with Retry-After. Use backoff with jitter for reads. Never replay an ambiguous write automatically.
- QUANT_PG_POOL_SIZE defaults to 4, capped at 32 per process. The optional runtime requires requirements-postgres.txt. Acquisition waits up to two seconds with at most 32 waiters. The disposable PostgreSQL test forces a single connection through alternating workspace reads and a failed write, then checks that the unscoped connection sees no trades.
- The authenticated /api/performance route reports analysis, timeframe and encoding cache counts plus aggregate upstream activity. Only analysis and report encoding is shared. Quotes retain independent freshness checks. The market-data REST helper allows four concurrent requests per host and defers new calls after HTTP 429 or HTTP 503 with Retry-After. Yahoo's dedicated session keeps its own throttling logic. News and other independent clients have separate limits.
- A production capacity decision still requires a sustained test on the intended hardware with representative position histories, simultaneous cold symbol requests, and actual provider latency within licensed quotas. Track queue lag, missed jobs, 503s and stale quotes separately from successful throughput.
