"""End-to-end analysis for one instrument: data -> features -> walk-forward -> backtest -> live signal."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
import sklearn
from . import model as model_backend
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import data as D
from .sessions import next_bar_close
from .analyst import report as analyst_report
from .backtest import BacktestConfig, backtest_positions, run_backtest, trend_position
from .features import add_market_context, build_features, make_target
from . import journal as J
from .model import DirectionModel, ModelConfig, WalkForwardResult, calibrate, momentum_baseline, walk_forward
from .mtf import matrix as mtf_matrix
from .macro import crypto_regime_peek, macro_peek
from .news import headlines
from .signals import regime, trade_plan
from .market_evidence import LiquidityVolumeAgent, NewsEvidenceAgent

COST_BPS = {"crypto": 15.0, "stock": 5.0}  # per side, consistent with the paper trader
TARGET_VOL = {"crypto": 0.40, "stock": 0.15}
BENCH = {"crypto": "BTC", "stock": "SPY"}

_cache: dict = {}


def _safe(fn):
    try:
        return fn()
    except Exception as e:  # macro context is optional - never fail the analysis over it
        print(f"{fn.__name__}: {e}")
        return None
from .work_cache import WorkCache
_analysis_work = WorkCache(capacity=128, workers=max(1, int(os.environ.get('QUANT_ANALYSIS_WORKERS', '2'))))


def analyze(symbol: str, asset_class: str, interval: str = "1d", horizon: int = 1,
            bars: int = 5000, ttl: float = 300) -> dict:
    # Bars and demo mode must not collide with a different analysis request.
    # The embedded timeframe table includes 1m signals, even on daily views.
    key = (symbol.upper(), asset_class, interval, horizon, bars, D.DEMO, int(time.time() // 60))
    return _analysis_work.run(key, ttl, lambda: _analyze(*key[:4], bars=bars))


BAR_S = D.INTERVAL_SECONDS
# Each timeframe's call is checked after a horizon that suits it: (resolve on, number of those bars).
MTF_HORIZON = {"1m": ("1m", 15), "3m": ("3m", 10), "15m": ("15m", 8), "30m": ("30m", 8),
               "1h": ("1h", 6), "4h": ("4h", 6), "1d": ("1d", 5), "1w": ("1d", 20)}


def _safe_call(fn, *a):
    try:
        return fn(*a)
    except Exception as e:
        print(f"{fn.__name__}: {e}")
        return None


def _journal(symbol, asset, interval, horizon, df, p_now, plan, analysis, mtf, calibration=None) -> dict | None:
    """Resolve this market's due predictions, log today's, return its track record."""
    try:
        bar_ts = int(df.index[-1].timestamp())
        bs = BAR_S[interval]
        closes = df["close"]
        J.resolve_with(symbol, asset, interval, closes)
        price = float(closes.iloc[-1])
        evidence = None
        if (asset == "crypto" and symbol in ("BTC", "ETH") and interval == "4h"
                and horizon == 1 and calibration and calibration.get("audit")):
            evidence = dict(calibration_version=1, raw=calibration["raw"],
                            prior=calibration["audit"]["prior"])
        J.log(symbol, asset, interval, "ml", bar_ts, horizon * bs, price,
              p_up=p_now, label=f"P(up) {p_now:.0%}", factors=evidence)
        J.log(symbol, asset, interval, "trend", bar_ts, 5 * bs, price, score=float(plan["exposure"]), label=plan["action"])
        sc = analysis["scores"]
        J.log(symbol, asset, interval, "desk_next", bar_ts, bs, price, score=sc["next"], label=analysis["horizons"][0]["verdict"])
        J.log(symbol, asset, interval, "desk_swing", bar_ts, 10 * bs, price, score=sc["swing"],
              label=analysis["horizons"][1]["verdict"], factors=analysis["factor_scores"])
        for row in (mtf or {}).get("rows", []):
            if row.get("ok") and row.get("freshness", {}).get("fresh"):
                res_iv, n = MTF_HORIZON[row["tf"]]
                J.log(symbol, asset, interval, f"mtf_{row['tf']}", int(pd.Timestamp(row["as_of"]).timestamp()),
                      n * BAR_S[res_iv], row["price"], score=row["score"], label=row["label"], res_interval=res_iv)
        if interval != "1d":
            daily = D._cache_get(f"{asset}:{symbol}:1d:2000", 86400)
            if daily is None:
                daily = D._cache_get(f"{asset}:{symbol}:1d:5000", 86400)
            if daily is not None:
                J.resolve_with(symbol, asset, "1d", daily["close"])
        since = J.policy_since()
        return {"swing_review": J.swing_review(symbol, asset, interval),
                "market": J.track_record(asset, symbol), "asset_class": J.track_record(asset),
                # The number that says whether the current rules work: calls made since they took effect.
                "current_rules": J.track_record(asset, since=since) if since else None, "rules_since": since}
    except Exception as e:
        print(f"journal: {e}")
        return None


_MODEL_SRC = [os.path.join(os.path.dirname(__file__), f) for f in ("model.py", "features.py")]


def _model_cache_key(symbol, asset_class, interval, horizon, df, X, fwd, cfg):
    # Timestamp and row count alone miss provider revisions and estimator changes.
    backend = model_backend.lgb if cfg.use_gbm else None
    identity = dict(symbol=symbol, asset=asset_class, interval=interval,
                    horizon=horizon, config=asdict(cfg), sklearn=sklearn.__version__,
                    lightgbm=backend.__version__ if backend is not None else None,
                    columns=list(X.columns), provider=df.attrs.get("provider"))
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    for path in _MODEL_SRC:
        digest.update(Path(path).read_bytes())
    for values in (X, fwd):
        digest.update(pd.util.hash_pandas_object(values, index=True).values.tobytes())
    return "wf:" + digest.hexdigest()


def _model_results(symbol, asset_class, interval, horizon, df, X, fwd, cfg):
    key = _model_cache_key(symbol, asset_class, interval, horizon, df, X, fwd, cfg)
    hit = None if D.DEMO else D._cache_get(key, 7 * 86400)
    if hit is not None:
        meta = hit.attrs
        return WalkForwardResult(hit["p"], hit["f"], meta["metrics"]), meta["p_now"], meta["importance"]
    wf = walk_forward(X, fwd, cfg)
    # Final model on all labelled history -> live prediction for the latest closed bar.
    lab = X.join(fwd.rename("f")).dropna(subset=["f"])
    lab = lab[lab.drop(columns="f").notna().mean(axis=1) > 0.8].iloc[-(cfg.max_train or len(lab)):]
    final = DirectionModel(cfg).fit(lab.drop(columns="f"), lab["f"])
    p_now = float(final.predict_proba(X.iloc[[-1]])[0])
    importance = final.feature_importance()
    if not D.DEMO:
        frame = pd.DataFrame({"p": wf.proba, "f": wf.fwd})
        frame.attrs.update(metrics=wf.metrics, p_now=p_now, importance=importance)
        D._cache_put(key, frame)
    return wf, p_now, importance


def _analyze(symbol: str, asset_class: str, interval: str, horizon: int, bars: int) -> dict:
    t0 = time.time()
    inst = D.Instrument(symbol, asset_class, interval)
    df, provider = D.load(inst, bars)
    bench_df = None
    if symbol != BENCH[asset_class]:
        try:
            bench_df, _ = D.load(D.Instrument(BENCH[asset_class], asset_class, interval), bars)
        except D.DataError:
            pass

    # Multi-timeframe matrix and news download in parallel with model training.
    pool = ThreadPoolExecutor(2)
    mtf_future = pool.submit(_safe_call, mtf_matrix, symbol, asset_class, df if interval == "1d" else None)
    news_future = pool.submit(headlines, symbol.upper(), asset_class)

    X = add_market_context(build_features(df), bench_df, df)
    fwd = make_target(df, horizon)
    cfg = ModelConfig(horizon=horizon, min_train=min(750, int(len(df) * 0.4)),
                      step=max(20, len(df) // 60))
    wf, p_raw, importance = _model_results(symbol, asset_class, interval, horizon, df, X, fwd, cfg)
    p_now, calibration = calibrate(wf.proba, wf.fwd, p_raw, horizon=horizon)

    bt_cfg = BacktestConfig(horizon=horizon, cost_bps=COST_BPS[asset_class], mode="long_only",
                            target_vol=TARGET_VOL[asset_class], bars_per_year=inst.bars_per_year)
    idx = wf.proba.index
    trend = trend_position(df["close"])
    gate = (wf.proba >= 0.48).astype(float)  # ML "bear gate": flat when the model is bearish
    bt = backtest_positions(trend.reindex(idx).fillna(0), df["close"], bt_cfg, df['open'])
    bt_ml = run_backtest(wf.proba, df["close"], bt_cfg, df['open'])
    bt_blend = backtest_positions(0.5 * trend.reindex(idx).fillna(0) + 0.5 * gate, df["close"], bt_cfg, df['open'])

    plan = trade_plan(df, p_now, float(trend.iloc[-1]), wf.metrics, TARGET_VOL[asset_class], inst.bars_per_year)
    fresh = D.freshness(asset_class, interval, df.index[-1].timestamp())
    if not fresh['fresh']:
        plan.update(action='WAIT — STALE DATA', tone='neutral', exposure=0.0, account_risk_pct=0.0,
                    reason='Historical bars are stale. Refresh the feed before considering a new trade.')
    recent = wf.proba.iloc[-250:]
    analysis = analyst_report(df, bench_df, plan, wf.metrics, p_now, asset_class, interval,
                              inst.bars_per_year, news_future.result(),
                              # Cached-only: the analysis never waits on world-economy downloads.
                              _safe(macro_peek), _safe(crypto_regime_peek) if asset_class == "crypto" else None,
                              learned=J.learned_weights(asset_class))
    mtf = mtf_future.result()
    pool.shutdown(wait=False)
    fresh = D.freshness(asset_class, interval, df.index[-1].timestamp())
    if not fresh['fresh']:
        plan.update(action="WAIT — STALE DATA", tone="neutral", exposure=0.0, account_risk_pct=0.0,
                    reason="A newer candle is due. Refresh before considering an entry.")
    record = _journal(symbol.upper(), asset_class, interval, horizon, df, p_now, plan, analysis, mtf, calibration) if fresh['fresh'] else None
    return {
        "symbol": symbol.upper(), "asset_class": asset_class, "interval": interval, "horizon": horizon,
        "provider": provider, "bars": len(df), "start": str(df.index[0]), "end": str(df.index[-1]),
        "data_age_seconds": fresh["age_seconds"],
        "valid_until": next_bar_close(asset_class, interval, df.index[-1].timestamp()) if fresh["fresh"] else None,
        "freshness": fresh, "discarded_before_gap": df.attrs.get("discarded_before_gap", 0),
        "last_price": float(df["close"].iloc[-1]),
        "change_pct": float((df["close"].iloc[-1] / df["close"].iloc[-2] - 1) * 100),
        "signal": plan, "regime": regime(df), "mtf": mtf, "calibration": calibration, "journal": record,
        "analysis": analysis,
        "market_evidence": LiquidityVolumeAgent().run(df, asset_class, interval),
        "news_evidence": NewsEvidenceAgent().run(news_future.result()),
        "validation": {k: v for k, v in wf.metrics.items()},
        "momentum_baseline_accuracy": momentum_baseline(wf.fwd, np.log(df["close"]).diff(horizon)),
        "backtest": {"ml_input": "raw walk-forward scores, before live calibration", "config": bt_cfg.__dict__, **bt, "ml": bt_ml["strategy"], "blend": bt_blend["strategy"]},
        "features": importance,
        "proba_history": [{"t": int(t.timestamp()), "p": float(p)} for t, p in recent.items()],
        "ohlcv": D.to_json_bars(df, 400),
        "compute_seconds": round(time.time() - t0, 2),
    }
