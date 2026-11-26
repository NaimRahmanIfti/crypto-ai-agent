# Quant AI Terminal

A private **paper-only stock and crypto research terminal**. It combines cached market data, chart rules, a walk-forward ML diagnostic, headline/macro context and an internal paper ledger. The current strategies have **not demonstrated a reliable live trading edge**. “LONG”, “SHORT” and analyst views are research outputs, not validated execution recommendations.

## Features

- **Stocks and crypto:** searchable instruments, provider freshness checks and multi-timeframe research.
- **Interactive charts:** candlesticks, volume, EMA overlays, zoom, pan, crosshair inspection and a measurement ruler.
- **Explainable signals:** technical, headline and macro context with entry, stop, target and horizon information.
- **Paper trading:** separate account and shadow books, configurable costs, exposure limits and an auditable history.
- **Performance reporting:** net results, drawdown, coverage limitations and immutable forward-validation infrastructure.
- **Private dashboard:** invite-based authentication, responsive layout and reduced-motion support.

![Quant AI Terminal dashboard — synthetic test data](reports/upgrade/desktop.png)

*Screenshot uses explicitly synthetic data. It demonstrates the interface, not investment performance.*

[Quick start](#install-and-run) · [Architecture](#actual-architecture) · [Configuration](#configuration) · [Testing](#verify) · [Scaling](docs/scaling.md) · [Forward validation](docs/validation.md)

Read the [audit](reports/audit/REVIEW.md), [paper results](reports/audit/paper.md) and [matched historical evaluation](reports/audit/evaluation.md) before interpreting accuracy or P&L. Historical model tests, forecast hit rates and paper trade returns measure different things. Never combine the account and unconstrained shadow book as one portfolio.

## Install and run

Use Python 3.12 (the version tested for this audit). On macOS, LightGBM may require the OpenMP runtime installed through your package manager.

```sh
git clone --branch rebuild-quant-terminal https://github.com/NaimRahmanIfti/crypto-ai-agent.git
cd crypto-ai-agent
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
QUANT_PAPER_AUTOSTART=0 python server.py
```

Open http://localhost:8000. The first start prints a one-use administrator setup link. Existing accounts are retained in `state/auth.db`. Admins invite members; there is no public signup. `python scripts/admin.py --help` describes account maintenance. Keep the service on loopback unless you deliberately configure an authenticated HTTPS reverse proxy.

`QUANT_PAPER_AUTOSTART=0` disables the automatic paper-management/scan worker for review; manual demo actions remain available. Omitting it starts that worker, which also respects the saved auto-entry setting. Disabling auto-entry in the UI still permits management of existing paper trades. **No real broker order adapter is implemented.** Exported tickets are not executed orders.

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
python -m pip install pytest
python -m pytest -q
python scripts/diagnose.py
python scripts/audit_report.py
python scripts/audit_evaluate.py
```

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
`python scripts/forward_report.py` report registered trials. Automatic strategy
registration, decision production and outcome collection are not yet wired to the
desk; an empty ledger is not evidence of a profitable strategy. No automatic
promotion is enabled. `/api/news/evidence` reports actual archival coverage.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `8000` | Local HTTP port |
| `QUANT_DEMO` | unset | Set to `1` for clearly labeled synthetic data |
| `QUANT_PAPER_AUTOSTART` | `1` | Set to `0` to disable automatic paper workers |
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
