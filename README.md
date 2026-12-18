# Quant AI Terminal

A private **paper-only stock and crypto research terminal**. It combines cached market data, chart rules, a walk-forward ML diagnostic, headline/macro context and an internal paper ledger. The current strategies have **not demonstrated a reliable live trading edge**. “LONG”, “SHORT” and analyst views are research outputs, not validated execution recommendations.

**What happens when a scan crashes after writing a trade?** The terminal pauses the account for review. The owner can acknowledge the interrupted job once. An expired scan stays closed, so a retry cannot silently duplicate the trade. [Worker design](docs/paper-workers.md) · [Concurrency tests](tests/test_paper_jobs.py)

```mermaid
flowchart LR
  A[Market feeds] --> B[Freshness and gap checks]
  B --> C[Python analysis API]
  C --> D[Browser and Canvas charts]
  D --> E[Authenticated review]
  E --> F[(SQLite or PostgreSQL)]
  G[Paper worker] --> F
```

## Release checks

December 18, 2026 · isolated accounts · real orders disabled

| Check | Observed result |
|---|---|
| Python suite with temporary PostgreSQL | 344 passed, zero skipped |
| Chrome fixture | 21 checks passed on synthetic data, no page errors or mobile overflow |
| Fresh Binance data | BTC chart rendered with 3,410 closed daily candles. A separate BTC and ETH probe checked 2,000 bars each. |
| Daily stock history | Nasdaq timed out and Yahoo returned HTTP 429. The added Stock Analysis feed supplied 1,254 verified daily bars each for SPY and GOOGL. Both charts, explanations and model results rendered in Chrome. |
| [Historical selection replay](reports/selection/README.md) | Six crypto markets and four US securities. The stock filter reduced net results from +13.08R to −13.27R. It remains disabled. |

## Features

- **Stocks and crypto:** searchable instruments, provider freshness checks and multi-timeframe research.
- **Interactive charts:** candlesticks, volume, EMA overlays, zoom, pan, crosshair inspection and a measurement ruler.
- **Explainable signals:** technical, headline and macro context with entry, stop, target and horizon information.
- **Paper trading:** separate account and shadow books, configurable costs, exposure limits and an auditable history.
- **Performance reporting:** net results, drawdown, coverage limitations and immutable forward-validation infrastructure.
- **Private dashboard:** invite-based authentication, responsive layout and reduced-motion support.

![Quant AI Terminal dashboard — synthetic test data](reports/ovo/chart.png)

*Screenshot uses explicitly synthetic data. It demonstrates the interface, not investment performance.*

[Quick start](#install-and-run) · [Architecture](#actual-architecture) · [Configuration](#configuration) · [Testing](#verify) · [Scaling](docs/scaling.md) · [Forward validation](docs/validation.md)

Read the [audit](reports/audit/REVIEW.md), [paper results](reports/audit/paper.md) and [matched historical evaluation](reports/audit/evaluation.md) before interpreting accuracy or P&L. Historical model tests, forecast hit rates and paper trade returns measure different things. Never combine the account and unconstrained shadow book as one portfolio.

## Install and run

Use Python 3.12 (the version tested for this audit). On macOS, LightGBM may require the OpenMP runtime installed through your package manager.

```sh
git clone https://github.com/NaimRahmanIfti/crypto-ai-agent.git
cd crypto-ai-agent
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
QUANT_PAPER_AUTOSTART=0 python server.py
```

Open http://localhost:8000. The first start prints a one-use administrator setup link. Existing accounts are retained in `state/auth.db`. Admins invite members; there is no public signup. `python scripts/admin.py --help` describes account maintenance. Keep the service on loopback unless you deliberately configure an authenticated HTTPS reverse proxy.

`QUANT_PAPER_AUTOSTART=0` disables the automatic paper-management/scan worker for review; manual demo actions remain available. Workers are off by default. Set `QUANT_PAPER_AUTOSTART=1` to start them. Each account must also opt in to automatic entries. Disabling auto-entry in the UI still permits management of existing paper trades. **No real broker order adapter is implemented.** Exported tickets are not executed orders.

Each signed-in user now gets a private paper ledger, agent results, alerts, tickets and theses in `state/accounts/<opaque key>/` (under `state/demo/` for synthetic data). Back up the authentication database and workspace directories together. Older shared files remain untouched and will no longer appear on the dashboard. Legacy positions receive no automatic management. Review their ownership offline before migrating anything. The audit CLI still defaults to the old ledger. Specify `--paper` for a particular workspace.

This is a single-process pilot. The market prediction journal, public market observations, research reports and risk configuration remain system-wide. See [pilot checks](docs/pilot-preflight.md) before considering external access.

To exercise the UI without internet: `QUANT_DEMO=1 QUANT_PAPER_AUTOSTART=0 python server.py`. Prices are explicitly synthetic. Demo state is separate from real-market paper state. Demo output is not performance evidence.

If a server is already running, stop that process with Ctrl-C and restart using the virtual environment. A code-version warning means the page/server versions differ; reload after restart. Do not kill every process on a port without checking its identity.

## Actual architecture

- Python `ThreadingHTTPServer`, NumPy/pandas, scikit-learn and LightGBM.
- Vanilla JavaScript/CSS, canvas charts, locally bundled Three.js 0.160.0 (MIT license in `web/vendor`). No React build step.
- SQLite for accounts, paper fills and forecast journal; local files for configuration and research caches.
- Market REST data → validated closed OHLCV → features → purged walk-forward logistic/LightGBM predictions → trend/analyst/timeframe views.
- A separate agent desk scans rule setups → adds context → bootstraps replay scenarios → sizes including estimated costs → gates freshness/risk → simulates paper fills.
- Forecast journal, automatic paper ledger and manual thesis history are separate records. The named “skills” in agent classes are descriptive metadata, not installed intelligent models.

## What is and is not supported

Daily US charts try Stock Analysis (up to five years), Nasdaq and Yahoo. The stock feed uses raw OHLC on a consistent price basis and omits the open session. The latest completed session can differ from the current quote. Intraday stock data still depends on Yahoo. If all sources fail, the chart, explanations and model results clear together. Use **Retry analysis** once the feed recovers. Economy loads independently.

**Demo trades** separates account positions from shadow ideas that did not qualify for the account. New accounts start empty. Use **Agents → Run the desk** for a manual paper scan. A scan can produce no trades. The historical replay shows up to five completed trend episodes from the selected chart, with next-open timestamps. Gross moves exclude costs and sizing. Use **Model lab** for the cost-adjusted backtest.

Quotes use Binance public data/Coinbase for crypto and Nasdaq/Yahoo fallbacks for stocks. Coverage, adjustment conventions, latency and history vary. Free endpoints can rate-limit or deny regional access. The instrument directory is not a promise of complete global coverage or reliable histories for every listed symbol. There is no guaranteed all-market real-time feed.

Timeframe availability depends on source and instrument. Short bars may be resampled from supported inputs; incomplete buckets are rejected. The current app does not provide a 130-minute interval. Stocks use the XNYS session calendar for freshness, market-session display and paper trading; it is not a global-exchange calendar.

The browser polls the backend; the backend can receive Coinbase WebSocket quotes for configured symbols and optional Alpaca stock quotes. REST remains the fallback. Candles show closed provider bars, not fabricated OHLC from polled quotes. Missing/stale timestamps fail entry checks. A fresh quote does not validate stale historical features. Short-horizon execution remains unsuitable for claims of reliable scalping: position management runs independently with a ten-second pause between passes; history requests can extend that cadence.

News sentiment is primarily lexicon-based; optional FinBERT scores language sentiment, not trade profitability. Future/undated/stale items are filtered. New RSS observations now archive first-seen timestamps and revisions. Earlier news availability and historical macro vintages cannot be reconstructed. Scenario weights are heuristic, not calibrated event probabilities.

## Measurement and learning

Main backtests now use next-open execution and include entry/rebalancing/liquidation costs (15 bps crypto, 5 bps stock per side). These are assumptions, not measured spread/impact. Paper trades support configured funding stress and short-borrow charges; defaults are zero and therefore unmodeled. Dividends and queue position remain unmodeled. Model walk-forward folds are purged, and calibration has a separate chronological holdout. Strategy choices have already seen much of the historical data, so this is **not an untouched strategy holdout**.

Paper reporting includes win rate, mean win/loss, profit factor, dollar expectancy, modeled costs and realized drawdown, with separate asset/timeframe/regime/policy groupings. Legacy regimes stay unknown. New paper equity marks are scheduled every minute. Sharpe requires a continuous complete segment spanning at least seven days; gaps remain missing and legacy marks are not fabricated. Shadow-book drawdown percentages have no defined capital basis. The UI suppresses annualized backtest metrics for samples shorter than three months.

Automatic factor-weight updates are disabled: candidate weights remain research diagnostics. Small paper samples cannot automatically promote unproven timeframes. Startup does not silently regrade historical predictions. A useful next learning loop is versioned champion/challenger testing on new, non-overlapping forward outcomes, with predefined risk and rollback criteria.

## Verify

```sh
python -m pip install -r requirements-test-full.txt
python scripts/test_full.py
python scripts/diagnose.py
python scripts/audit_report.py
python scripts/audit_evaluate.py
```

`test_full.py` starts a disposable PostgreSQL cluster on a private local socket and fails if any test is skipped. Use a non-root account. See [database tests](docs/postgres-migration.md) for system PostgreSQL setup.

`audit_report.py` reads the ledgers without rewriting history. Optional `--paper`, `--journal`, `--output` arguments allow frozen snapshots. `audit_evaluate.py` requires local real-history caches, refuses explicitly synthetic data, compares the committed backtest implementation with the working tree on identical predictions, records input hashes and doubles costs for stress testing. Missing histories are reported, not invented.

Browser smoke test: install Node Playwright (`npm install --no-save playwright`) and Chrome, start `python scripts/browser_fixture.py` in one terminal, then `node scripts/browser_smoke.cjs` in another. The fixture binds loopback port 8765, uses a disposable account/cache and never starts background trading. `PLAYWRIGHT_MODULE` and `CHROME_PATH` can select an existing installation. Screenshots and results go to `reports/upgrade/`. Stop the fixture with Ctrl-C after testing.

Personal files (`state/`, `.cache/`, `config/risk.json`, `.venv/`) are ignored by Git. Back them up before migrations. `QUANT_STATE_DIR`, `QUANT_CACHE_DIR`, `AUTH_DB` isolate test storage. The API's authentication/CSRF protections do not replace a production security review.

## Streaming and forward evidence

`QUANT_STREAMS=0` disables streaming. `QUANT_STREAM_SYMBOLS=BTC,ETH,SOL`
selects Coinbase USD products (maximum 30). Optional stock streaming uses
`ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, `ALPACA_DATA_FEED=iex` and
`QUANT_STOCK_STREAM_SYMBOLS`; coverage depends on entitlements. Secrets belong
in the environment, never Git. TLS certificate and hostname verification stay on;
`SSL_CERT_FILE` may point to a trusted organizational CA bundle.

`python scripts/feed_probe.py` performs a bounded, isolated diagnostic without
placing paper trades. `/api/feeds` distinguishes connection health from data
freshness. Quote snapshots are sampled, not a complete tick archive; validated
REST candles remain the chart and strategy source.

The immutable forward-validation ledger and integration contract are documented
in [docs/validation.md](docs/validation.md). `/api/forward` and
`python scripts/forward_report.py` report registered trials. For the BTC and ETH four-hour research comparison use the
[macOS background job or foreground worker](docs/validation.md#macos-background-collection).
Check the last cycle with `python scripts/collect_forward.py --health`. The collector only writes observations
to the validation ledger. No automatic promotion is enabled. `/api/news/evidence` reports actual archival coverage.

## Security

Before using an external hostname, follow the [security and recovery runbook](docs/production-security.md). The HTTPS pilot requires a matching public origin, secure cookies, encrypted authenticator seeds and administrator two-step sign-in. Paper-history downloads are disabled unless explicitly enabled.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `8000` | Local HTTP port |
| `QUANT_DEMO` | unset | Set to `1` for clearly labeled synthetic data |
| `QUANT_PAPER_AUTOSTART` | `0` | Set to `0` to disable automatic paper workers |
| `QUANT_STREAMS` | `1` | Enable streaming in live-data mode |
| `QUANT_ANALYSIS_WORKERS` | `2` | Maximum distinct analyses running concurrently |
| `QUANT_STATE_DIR` | `state/` | Persistent local research state |
| `QUANT_CACHE_DIR` | `.cache/` | Provider and model caches |
| `AUTH_DB` | `state/auth.db` | Authentication database override |

Risk and cost settings are in local `config/risk.json`. Keep credentials in environment
variables and private state outside version control. Analysis uses a bounded cache;
overload returns HTTP 503 with `Retry-After`. See the [scaling guide](docs/scaling.md)
before planning a public deployment. This repository does not claim a tested
concurrent-user capacity.

## Repository layout

```text
engine/          Data, features, models, signals, feeds and paper-trading agents
web/             Dashboard, interactive charts and bundled visual assets
scripts/         Diagnostics, evaluations and isolated browser checks
tests/           Automated regression tests
reports/         Dated audit evidence and explicitly labeled UI fixtures
docs/            Scaling and forward-validation contracts
.devcontainer/   Python development-container configuration
server.py        Authenticated local application server
```

## Development and contributions

Create a feature branch, keep changes focused, and run the relevant regression tests.
For model or execution changes, include data provenance, chronological evaluation,
cost assumptions and coverage limitations. Never replace missing market observations
with unlabeled synthetic data or rewrite historical results to improve a score.
For UI changes, exercise desktop and mobile flows using the isolated browser fixture.
Do not commit credentials, account databases, local caches or personal trading state.

Open an issue with reproduction steps, Python version and sanitized error details.
For a suspected security issue, avoid including credentials or personal data in a
public issue. Third-party Three.js attribution is retained in `web/vendor/`.

## Project status

This is an actively developed research application. Automatic strategy promotion
and the end-to-end autonomous forward-learning loop are not implemented. Stock
streaming requires provider credentials and appropriate entitlements. Fresh-install
and container checks may depend on network and system dependencies; recorded
results are specific to the environment and revision tested. No return or monthly
profit target is guaranteed. Real-money order execution is not implemented.

## Optional PySpark analytics

A small offline Spark job summarizes cached market returns and volatility. See [setup and usage](docs/pyspark.md). It is separate from the web server and requires no AWS resources.

### Private paper data and recovery

Keep snapshots on encrypted storage outside the checkout. Stop the server and all writers before using the [backup and recovery tool](docs/workspace-backup.md). The optional [PostgreSQL importer](docs/postgres-migration.md) validates a frozen copy by default. It does not switch the server database. See the [private container pilot](docs/private-pilot.md) for the explicit PostgreSQL switch, worker isolation, recovery drill and AWS deployment steps.

Scheduled entries remain off by default. When enabled, a persistent queue tracks per-account scans. If Demo trades shows a review pause, check open positions and trade history before acknowledging. See [worker recovery and limits](docs/paper-workers.md).

## Strategy research

The [four-hour regime experiment](reports/phase4/regimes.md) compares BTC and ETH signals against random entries with equal time invested. Run `python3 scripts/regime_trial.py` with the frozen data cache to reproduce it offline. The experimental rules remain disabled.

See the [probability calibration audit](reports/phase4/calibration.md). The Track record view shows historical coverage and accuracy at several confidence levels. Run `python3 scripts/calibration_forward.py` for separately recorded four-hour forecasts.

The [controlled learning monitor](reports/phase4/learning.md) tracks separate four-hour crypto experiments by symbol in Track record. Run `python3 scripts/learning_trial.py` with the original Phase 4 cache for the historical replay. No proposal is automatically applied.

Run `python3 scripts/challenge.py` with the Phase 4 snapshots for the [paired spot strategy comparison](reports/phase4/challenge.md), including costs, drawdown and Sharpe.

See [paper risk limits](docs/paper-risk.md) for sizing, cost stress, correlated exposure, drawdown pauses and how to read the remaining loss budget.

See the [authenticated performance benchmark](docs/pilot-performance.md) for local measurements and deployment limits.
