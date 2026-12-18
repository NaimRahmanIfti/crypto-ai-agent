"""Fixed-window comparison. Never reads or writes the paper account."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evidence_trial import SOURCE, history
from scripts.profit_replay import stock_history, STOCK_HASHES
from engine import data as D
from engine.bar_integrity import contiguous_history

OUT = ROOT/'reports/selection'
SPEC = json.loads((OUT/'protocol.json').read_text())


def snapshot(symbol, fetch=False):
    if symbol in STOCK_HASHES:
        return stock_history(symbol)
    if symbol in ('BTC','ETH'):
        frame, digest = history(symbol, False)
        return frame.tail(3000), digest
    if symbol not in SPEC['new_markets']:
        raise ValueError('Unexpected symbol')
    end = pd.Timestamp(SPEC['before_utc'])
    path = ROOT/'.cache/selection-v1'/f'{symbol}USDT.json'
    if fetch and not path.exists():
        cutoff = int(end.timestamp()*1000)-1
        rows = []
        for _ in range(3):
            part = D._get(SOURCE,dict(symbol=symbol+'USDT',interval='4h',limit=1000,endTime=cutoff),timeout=15)
            if len(part)!=1000:
                raise ValueError('Incomplete page')
            rows = [row[:6] for row in part]+rows
            cutoff = part[0][0]-1
        raw = json.dumps(rows,separators=(',',':')).encode()
    else:
        raw = path.read_bytes()
    frame = pd.DataFrame(json.loads(raw),columns=['timestamp',*D.COLS])
    frame.index = pd.to_datetime(frame.pop('timestamp'),unit='ms',utc=True)
    df = contiguous_history(frame,D.Instrument(symbol,'crypto','4h'),end.timestamp())
    if len(frame)!=3000 or len(df)!=3000 or df.index[-1]!=end-pd.Timedelta(hours=4):
        raise ValueError('Invalid snapshot')
    if fetch and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as handle:
            handle.write(raw)
    return df,hashlib.sha256(raw).hexdigest()


def evaluate(symbol, df):
    from engine.strategy_selection import FIELDS, path_r, support, supported
    from engine.features import atr
    from engine.agents.risk import replay
    from engine.costs import assumptions, entry_cost_r, side_rate

    asset = 'stock' if symbol in STOCK_HASHES else 'crypto'
    cfg = SPEC[asset]
    horizon = cfg['horizon']
    model = assumptions(asset)
    rate = side_rate(model)
    if abs(rate*10000-cfg['bps_per_side']) > 1e-9:
        raise ValueError('Cost model changed')
    ema = df.close.ewm(span=50,adjust=False).mean()
    width = 2*atr(df)/df.close
    bars = df[FIELDS].to_numpy()
    changes = np.diff(np.log(df.close.to_numpy()))
    rows = []
    for i in range(SPEC['test_start_index'],len(df)-horizon,horizon):
        entry = df.close.iloc[i]
        side = 1 if entry > ema.iloc[i] else -1
        risk = width.iloc[i]
        stop, target = entry*(1-side*risk), entry*(1+side*2*risk)
        cost = entry_cost_r(model,entry,stop,target,'LONG' if side==1 else 'SHORT',
                            (14 if asset=='stock' else 2)*86400,1.5)
        base = replay(changes[i-500:i],entry,stop,target,side,horizon)['expected_r'] > cost
        profile = support(df.iloc[:i+1],entry,stop,target,side,horizon)
        keep = base and supported(profile,cost)
        gross = path_r(bars[None,i+1:i+1+horizon,:],risk,2*risk,side)[0]
        friction = rate*(2+side*gross*risk)/risk
        rows.append(dict(symbol=symbol,ts=df.index[i+1].timestamp(),side=side,
                         base=bool(base),keep=bool(keep),net=float(gross-friction),
                         doubled=float(gross-2*friction)))
    return rows


def stats(rows):
    r = np.array([x['net'] for x in rows])
    wins, losses = r[r>0], r[r<0]
    return dict(trades=len(r),wins=len(wins),losses=len(losses),net_r=float(r.sum()),
                doubled_cost_r=sum(x['doubled'] for x in rows),
                win_rate=len(wins)/len(r) if len(r) else None,
                expectancy_r=float(r.mean()) if len(r) else None,
                profit_factor=float(wins.sum()/-losses.sum()) if len(losses) else None)


def compare(rows, days=None):
    from engine.validation import block_uncertainty
    base = [x for x in rows if x['base']]
    keep = [x for x in base if x['keep']]
    skipped = [x for x in base if not x['keep']]
    out = dict(opportunities=len(rows),control=stats(base),candidate=stats(keep),skipped=stats(skipped))
    if days:
        out['paired_delta_r_per_opportunity'] = block_uncertainty(
            [(x['ts'],-x['net'] if x['base'] and not x['keep'] else 0.) for x in rows],days*86400)
        # Exact expected result of random thinning at equal counts by symbol and direction.
        groups = {(x['symbol'],x['side']) for x in base}
        out['random_equal_count_expected_r'] = sum(
            sum(x['keep'] for x in group)*sum(x['net'] for x in group)/len(group)
            for k in sorted(groups) for group in [[x for x in base if (x['symbol'],x['side'])==k]])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch',action='store_true')
    args = parser.parse_args()
    if D.DEMO:
        raise ValueError('Real history only')
    hashes = json.loads((OUT/'sources.json').read_text())
    data = {}
    for s in SPEC['new_markets']+SPEC['reference_markets']:
        frame,digest = snapshot(s,args.fetch)
        if digest!=hashes[s]:
            raise ValueError(f'{s} snapshot changed')
        data[s] = evaluate(s,frame)
    report = {'protocol_sha256':hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest(),
              'symbols':{s:compare(rows) for s,rows in data.items()}}
    for key,symbols in [('new',SPEC['new_markets']),('reference_crypto',['BTC','ETH']),
                        ('reference_stock',list(STOCK_HASHES))]:
        result = compare([x for s in symbols for x in data[s]],14 if key=='reference_stock' else 2)
        report[key] = result
        print(key,json.dumps(result))
    (OUT/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
