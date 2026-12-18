"""Reproduce historical execution diagnostics on the local research snapshots."""
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from engine import data, signals, sessions, controlled_learning as learning
from engine.analyst import report
from engine.bar_integrity import contiguous_history
from engine.profit_validation import compare, net
from scripts.evidence_trial import history

OUT = ROOT/'reports/profitability'


STOCK_HASHES = {
    "SPY": "14c3bf8d981c5bb076e378b3de9fbb4065680e59101d730d0d4a37ac11a42db9",
    "QQQ": "bef98dae6f3c2c80fa0c6c4d9073c08edddd261c2e602a98b62fd7cd4acdc898",
    "MSFT": "8c6ecb3e26e4f1a9306f5e51695ba5756da5d3089b27a556b02d7d811bf6c282",
    "AAPL": "126ada40bb53fff5f212b95c0d41420a6b609d7300fe3a8594e16cbafa933a53"
}


def stock_history(symbol):
    expected = STOCK_HASHES[symbol]
    file = ROOT/'.cache/validation-review'/f'{symbol}-{expected}.csv'
    if file.exists():
        if hashlib.sha256(file.read_bytes()).hexdigest()!=expected:
            raise ValueError('Stored Nasdaq snapshot changed')
        df = pd.read_csv(file,index_col=0,parse_dates=True,float_precision='round_trip')
    else:
        df = data._cache_get(f'stock:{symbol}:1d:5000',10**9)
        if df is None or df.attrs.get('provider') != 'nasdaq':
            raise ValueError('Expected local Nasdaq history')
    # Same cutoff for all equities before the missing SPY session.
    df = df.loc[:'2026-04-17'].tail(2000)
    if str(df.index[-1].date()) != '2026-04-17':
        raise ValueError('Stock cutoff missing')
    clock = sessions.bar_close('stock','1d',df.index[-1].timestamp())+1
    df = contiguous_history(df,data.Instrument(symbol,'stock','1d'),clock)
    if len(df)!=2000:
        raise ValueError('Incomplete stock series')
    if hashlib.sha256(df.to_csv().encode()).hexdigest()!=expected:
        raise ValueError('Nasdaq history differs from the original research window')
    return df, expected


def replay(symbol):
    crypto = symbol in ('BTC','ETH')
    if crypto:
        df, digest = history(symbol,False)
        old = json.loads((ROOT/'reports/phase4/learning.json').read_text())[symbol]
        if digest != old['sha256']:
            raise ValueError('Frozen crypto data changed')
        asset, interval, annual, cost = 'crypto','4h',2190,15
        start = 4100
    else:
        df, digest = stock_history(symbol)
        asset, interval, annual, cost = 'stock','1d',252,5
        start = len(df)-1101
    labels = signals.regime_history(df)
    train, rows = [], []
    for i in range(start,len(df)-11,11):
        prefix = df.iloc[:i+1]
        context = report(prefix,None,dict(action='WAIT',exposure=0,stop=0,
                         take_profit_1=2*float(prefix.close.iloc[-1])),{},.5,
                         asset,interval,annual,dict(n=0))
        factors = context['factor_scores']
        if crypto and i<6300:
            train.append(dict(start=i,end=i+10,known=i+10,factors=factors,
                              ret=float(np.log(df.close.iloc[i+10]/df.close.iloc[i]))))
            if len(train)==learning.TRAIN:
                review = learning.review(train)
                if review['fingerprint'] != old['fingerprint'] or review['changes'] != old['changes']:
                    raise ValueError('Learning policy or training factors changed')
            continue
        state = labels.iloc[i]
        row = dict(time=df.index[i+1].timestamp(),exit_time=df.index[i+11].timestamp(),
                   regime=state.trend+'/'+state.volatility,
                   fixed=bool(learning.blend(factors,{})>.12))
        row['return'] = float(df.open.iloc[i+11]/df.open.iloc[i+1]-1)
        if crypto:
            row['proposed'] = bool(learning.blend(factors,review['changes'])>.12)
        rows.append(row)
    windows = {'later':rows[:100]}
    if crypto:
        windows['extension'] = rows[100:]
    result = dict(sha256=digest,interval=interval,bars=len(df),source='Binance' if crypto else 'Nasdaq',
                  start=str(df.index[0]),end=str(df.index[-1]),windows={})
    for k, sample in windows.items():
        result['windows'][k] = dict(start=str(pd.Timestamp(sample[0]['time'],unit='s',tz='UTC')),
            end=str(pd.Timestamp(sample[-1]['exit_time'],unit='s',tz='UTC')),
            buy_hold_net=net(float(df.open.loc[pd.Timestamp(sample[-1]['exit_time'],unit='s',tz='UTC')]/
                                  df.open.loc[pd.Timestamp(sample[0]['time'],unit='s',tz='UTC')]-1),cost),
            costs={str(b):compare(sample,b,144000 if crypto else 14*86400) for b in (0,cost,2*cost)})
    return result


if __name__=='__main__':
    results = {}
    for symbol in ('BTC','ETH','SPY','QQQ','MSFT','AAPL'):
        results[symbol]=replay(symbol)
        print(symbol, 'complete',flush=True)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'replay.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
