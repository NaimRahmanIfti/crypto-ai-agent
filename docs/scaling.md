# Server capacity

The current deployment is a single-process research server, not a validated public SaaS deployment. Cold analysis includes history fetching, walk-forward models, news and multiple timeframes. A warm cache does not establish cold-request latency.

Analysis now has a 128-entry LRU cache and at most two distinct computations in flight. Identical requests share work. Excess distinct requests receive HTTP 503 with Retry-After: 3. Expired results are never returned as fresh. Keys include history length and demo/live mode. QUANT_ANALYSIS_WORKERS controls parallelism; increase only after CPU, memory and provider-quota measurements. The authenticated /api/performance endpoint exposes hits, misses, active work, failures, rejections and cumulative computation time.

For wider use, implement next:
1. Move expensive analysis to bounded process workers behind persistent jobs. Return a job identifier immediately and let the existing UI poll completion. Separate ingestion and paper management from web workers.
2. Centralize market ingestion and shared cached results in Redis; deduplicate jobs across processes and version results by closed candle and strategy version. Apply provider-wide rate budgets and per-user quotas.
3. Migrate shared mutable account/job data to PostgreSQL before adding multiple application replicas. Keep exactly one elected paper scheduler and idempotent outcomes.
4. Serve static assets through an HTTPS reverse proxy; enforce authentication, connection limits, request timeouts and compression.
5. Measure p50/p95/p99 latency, CPU/RSS, queue depth and rejection rate under realistic cold/warm mixes, concurrent symbols and feed failures. Set a capacity target from those results, not an invented user count.

This patch preserves UI and signal calculations. It protects expensive analysis capacity; it does not bound all HTTP threads, optimize all endpoints, or claim multi-tenant production readiness. A profit target cannot substitute for independently demonstrated net expectancy and risk limits.
