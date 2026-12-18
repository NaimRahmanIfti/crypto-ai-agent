"""Closed-candle research evidence; no order execution or calibrated probabilities."""
import math
import time
import numpy as np
from . import data as D
from .sessions import bar_close

class LiquidityVolumeAgent:
    name = 'Liquidity and volume'
    def run(self, df, asset, interval, now=None):
        now = time.time() if now is None else now
        out = dict(status='WAIT', direction=None, relative_volume=None, levels={},
                   note='Need 21 valid closed candles.', source='OHLCV price-action proxy',
                   limitation='Candles cannot reveal resting stops, order-book depth or institutional intent.')
        if len(df)<21 or not {'open','high','low','close','volume'}.issubset(df.columns): return out
        bars=df.iloc[-21:]
        values=bars[['open','high','low','close']].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values<=0).any() or bars.index.has_duplicates or not bars.index.is_monotonic_increasing:
            out['note']='Invalid or unordered candles; analysis withheld.'; return out
        if (bars.high < bars[['open','close','low']].max(axis=1)).any() or (bars.low > bars[['open','close','high']].min(axis=1)).any():
            out['note']='Invalid OHLC ranges; analysis withheld.'; return out
        last=bars.iloc[-1]; at=bars.index[-1].timestamp(); step=D.INTERVAL_SECONDS[interval]
        closed_at=bar_close(asset,interval,at)
        if closed_at>now:
            out['note']='Latest candle is still forming; wait for its close.'; return out
        prior=bars.iloc[:-1]; high=float(prior.high.max()); low=float(prior.low.min())
        out.update(candle_time=at, reference_start=prior.index[0].timestamp(), as_of=closed_at, levels={'prior_high':high,'prior_low':low}, lookback=20)
        if not D.freshness(asset,interval,at,now)['fresh']:
            out['note']='Historical candles are stale; refresh data before reviewing a setup.'; return out
        vol=bars.volume.to_numpy(dtype=float)
        if not np.isfinite(vol).all() or (vol<0).any() or np.mean(vol[:-1])<=0:
            out['note']='Volume is missing or invalid; confirmation unavailable.'; return out
        ratio=float(vol[-1]/np.mean(vol[:-1])); out['relative_volume']=round(ratio,3)
        above=last.high>high and last.close<high
        below=last.low<low and last.close>low
        if above and below:
            out['note']='Both range edges were crossed and reclaimed; direction is ambiguous.'; return out
        if not (above or below):
            out['note']='No close back inside the prior 20-bar range after a boundary breach.'; return out
        out['direction']='LONG research' if below else 'SHORT research'
        out['invalidation']=float(last.low if below else last.high)
        out['note']=('Price crossed the prior low and closed back above it.' if below else 'Price crossed the prior high and closed back below it.')
        out['status']='REVIEW' if ratio>=1.5 else 'WAIT'
        out['note']+=f' Volume is {ratio:.2f}× the previous 20-bar mean. '
        out['note']+='Research threshold met; check costs, news and risk.' if ratio>=1.5 else 'Volume confirmation is below the 1.5× research threshold.'
        out['volume_limit']='Bar-based volume ratio; not adjusted for intraday time-of-day seasonality.'
        return out

class NewsEvidenceAgent:
    name='News evidence'
    def run(self, news, now=None):
        now=time.time() if now is None else now
        items=(news or {}).get('items',[]) if isinstance(news,dict) else []
        eligible=[]
        for item in items:
            try:
                published=float(item.get('t') or 0); seen=float(item.get('first_seen_at') or 0)
                if not (0<published<=now and 0<seen<=now and now-published<=86400): continue
                eligible.append({k:item.get(k) for k in ('title','source','link','t','first_seen_at','sentiment')})
            except (TypeError,ValueError): continue
        return {'status':'CONTEXT' if eligible else 'UNAVAILABLE','items':eligible[:5],
                'note':f'{len(eligible)} recent headlines with recorded local availability. Sentiment is context, not a forecast.' if eligible else 'No recent headlines with verified local receipt times. News confirmation is unavailable.'}
