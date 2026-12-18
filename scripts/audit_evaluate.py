"""Matched chronological model-OOS comparison, using local real-data caches only.

Historical samples have already influenced strategy selection: this is a model-OOS
regression audit, NOT an untouched strategy holdout. No optimization or live journals.
"""
import hashlib
import json
from pathlib import Path
import sys
import subprocess
import types
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import data as D
from engine.features import build_features, make_target
from engine.model import ModelConfig, walk_forward, calibrate, classification_metrics
from engine.backtest import BacktestConfig, positions_from_proba, run_backtest, backtest_positions, trend_position


def main():
    baseline = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    # Preserve the exact previous implementation, not a hand-made approximation.
    source = subprocess.check_output(['git', 'show', baseline + ':engine/backtest.py'], cwd=ROOT, text=True)
    legacy = types.ModuleType('audit_legacy_backtest')
    sys.modules[legacy.__name__] = legacy
    exec(compile(source, 'baseline/engine/backtest.py', 'exec'), legacy.__dict__)
    rows, errors = [], []
    jobs = [('BTC','crypto','1d'), ('ETH','crypto','1d'), ('SPY','stock','1d'), ('AAPL','stock','1d'),
            ('BTC','crypto','30m'), ('BTC','crypto','1m')]
    for symbol, asset, tf in jobs:
        df = None
        for count in (5000, 3000, 2000, 1000, 500):
            key = f'{asset}:{symbol}:{tf}:{count}'
            df = D._cache_get('checked-v1:' + key, 1e12)
            if df is None:
                df = D._cache_get(key, 1e12)
            if df is not None: break
        if df is None or len(df) < 900:
            errors.append({'symbol':symbol,'asset':asset,'tf':tf,'reason':'No cached real history with at least 900 bars'})
            continue
        df = df.iloc[-2500:].copy()
        if df.attrs.get('provider') == 'SYNTHETIC-DEMO': raise ValueError('Synthetic history refused')
        print('Evaluating', symbol, tf, len(df), flush=True)
        X = build_features(df)
        cfg = ModelConfig(min_train=max(400, int(len(df)*.55)), step=100, horizon=1)
        wf = walk_forward(X, make_target(df, 1), cfg)
        # Match timestamps exactly; the last signal needs two future opens.
        p = wf.proba[wf.proba.index < df.index[-2]]
        old_cfg = legacy.BacktestConfig(mode='long_only',cost_bps=10 if asset=='crypto' else 3,
                                       target_vol=.4 if asset=='crypto' else .15,bars_per_year=D.BARS_PER_YEAR[(asset,tf)])
        new_cfg = BacktestConfig(**{**old_cfg.__dict__,'cost_bps':15 if asset=='crypto' else 5})
        old = legacy.run_backtest(p,df.close,old_cfg)
        new = run_backtest(p,df.close,new_cfg,df.open)
        stress = run_backtest(p,df.close,BacktestConfig(**{**new_cfg.__dict__,'cost_bps':new_cfg.cost_bps*2}),df.open)
        _, cal = calibrate(wf.proba,wf.fwd,.5)
        # A separate fixed-unit episode ledger gives trade metrics; no pretending bar hit rate is trade win rate.
        pos = positions_from_proba(p, new_cfg)
        trades, entry, side, entry_i = [], None, 0, None
        from engine.performance import trade_metrics
        for at, val in pos.items():
            i = df.index.get_loc(at)+1
            desired = int(val > 0)
            price = float(df.open.iloc[i])
            if desired != side:
                if side:
                    fee = (entry + price)*new_cfg.cost_bps/1e4
                    trades.append(dict(status='CLOSED',closed=df.index[i].timestamp(),pnl=price-entry-fee,cost=fee,
                                       regime=entry_i))
                entry = price if desired else None
                # Entry regime from past bars only; does not retro-label historical paper trades.
                c = df.close.iloc[:i]
                entry_i = 'uptrend' if c.iloc[-1] > c.ewm(span=50).mean().iloc[-1] > c.ewm(span=200).mean().iloc[-1] else 'other'
                side = desired
        if side:
            price = float(df.open.iloc[df.index.get_loc(p.index[-1])+2]); fee=(entry+price)*new_cfg.cost_bps/1e4
            trades.append(dict(status='CLOSED',closed=df.index[df.index.get_loc(p.index[-1])+2].timestamp(),pnl=price-entry-fee,cost=fee,regime=entry_i))
        row = dict(symbol=symbol, asset=asset, interval=tf, bars=len(df), provider=df.attrs.get('provider','unknown'),
                   sha256=hashlib.sha256(df.to_csv().encode()).hexdigest(),test_start=str(p.index[0]),test_end=str(p.index[-1]),
                   test_bars=len(p),model=classification_metrics(p, wf.fwd.reindex(p.index)),before=old['strategy'],after=new['strategy'],double_cost=stress['strategy'],
                   calibration=cal,unit_trade_metrics=trade_metrics(trades),
                   unit_trade_regimes={r:trade_metrics([t for t in trades if t['regime']==r]) for r in {t['regime'] for t in trades}})
        trend = trend_position(df.close).reindex(p.index).fillna(0)
        row['trend_before'] = legacy.backtest_positions(trend, df.close, old_cfg)['strategy']
        row['trend_after'] = backtest_positions(trend, df.close, new_cfg, df.open)['strategy']
        row['annualization_reliable_sample'] = row['after']['years'] >= .25
        rows.append(row)
        print(f"  before Sharpe {row['before']['sharpe']:.3f}; corrected {row['after']['sharpe']:.3f}",flush=True)
    out = dict(baseline_commit=baseline,method='Purged walk-forward, fixed defaults, long/flat ML; no benchmark features; identical predictions in both executions.',
               limitations=['Previously researched historical sample, not a pristine strategy holdout.',
                            'Next-open assumes a fill at that open plus costs; no queue, impact, borrow or funding.',
                            'Unit trade ledger uses one unit per episode; strategy equity uses fractional volatility sizing. Different portfolios, explicitly labelled.',
                            'Annualized statistics for less than three months are hidden in the report; raw diagnostic values remain in JSON and are not reliable estimates.',
                            'Historical paper outcomes cannot be rerun accurately without original ticks/order events.'],rows=rows,errors=errors)
    path=ROOT/'reports/audit/evaluation.json'; path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(out,indent=2,allow_nan=False,default=float)+'\n')
    lines=['# Matched historical evaluation','','**Model out of sample; strategy selection is not independently held out.**','',out['method'],'',
           '| Asset | TF | Test bars | Accuracy | Base | Old Sharpe | Corrected Sharpe | Double-cost Sharpe | Corrected return | Max DD |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def sr(m): return 'N/A (<3 months)' if m['years'] < .25 else f"{m['sharpe']:.2f}"
    for r in rows:
        lines.append(f"| {r['symbol']} | {r['interval']} | {r['test_bars']} | {r['model']['accuracy']:.1%} | {r['model']['baseline_accuracy']:.1%} | {sr(r['before'])} | {sr(r['after'])} | {sr(r['double_cost'])} | {r['after']['total_return']:.1%} | {r['after']['max_drawdown']:.1%} |")
    lines += ['', '## Trend core on the same held-out timestamps', '',
              '| Asset | TF | Previous Sharpe | Corrected Sharpe | Corrected return |',
              '|---|---|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['symbol']} | {r['interval']} | {sr(r['trend_before'])} | {sr(r['trend_after'])} | {r['trend_after']['total_return']:.1%} |")
    lines += ['', '## Separate one-unit trade ledger', '',
              'One unit per long episode, after costs. These are not the volatility-sized portfolio above. Regime is observed at entry; unknown historical paper regimes are not reconstructed.', '',
              '| Asset | TF | Entry regime | Trades | Win rate | Avg win $ | Avg loss $ | PF | Expectancy $ |',
              '|---|---|---|---:|---:|---:|---:|---:|---:|']
    def num(x): return 'N/A' if x is None else f'{x:.2f}'
    for r in rows:
        for regime, m in {'all':r['unit_trade_metrics'], **r['unit_trade_regimes']}.items():
            lines.append(f"| {r['symbol']} | {r['interval']} | {regime} | {m['n']} | {num(m['win_rate']*100 if m['n'] else None)}% | {num(m['average_win'])} | {num(m['average_loss'])} | {num(m['profit_factor'])} | {num(m['expectancy'])} |")
    lines += ['','## Limitations','']+['- '+x for x in out['limitations']]+['','Skipped: '+json.dumps(errors),'']
    path.with_suffix('.md').write_text('\n'.join(lines))

if __name__=='__main__':main()
