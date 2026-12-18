"""Frozen BTC/ETH 4h experiment. Download is explicit. No desk or journal writes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import data as D
from engine.bar_integrity import contiguous_history

END = pd.Timestamp("2026-12-15T00:00:00Z")
COUNT = 9000
SYMBOLS = ("BTC", "ETH")
CACHE = ROOT / ".cache" / "trial-20261215"
OUTPUT = ROOT / "reports" / "phase4"
SOURCE = "https://data-api.binance.vision/api/v3/klines"


def history(symbol, fetch):
    path = CACHE / (symbol + "USDT.json")
    if fetch and not path.exists():
        end = int(END.timestamp()*1000)-1
        rows = []
        for _ in range(COUNT//1000):
            part = D._get(SOURCE, dict(symbol=symbol+'USDT', interval='4h',limit=1000,endTime=end))
            if len(part)!=1000:
                raise D.DataError("Incomplete snapshot")
            rows = [row[:6] for row in part] + rows
            end = part[0][0]-1
        raw = json.dumps(rows, separators=(',',':')).encode()
    else:
        raw = path.read_bytes()
    frame = pd.DataFrame(json.loads(raw),columns=['timestamp',*D.COLS])
    frame.index = pd.to_datetime(frame.pop("timestamp"),unit='ms',utc=True)
    data = contiguous_history(frame,D.Instrument(symbol,"crypto","4h"),END.timestamp())
    if len(data)!=COUNT or len(frame)!=COUNT:
        raise D.DataError("History must have 9000 complete contiguous bars")
    if fetch and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as f:
            f.write(raw)
    return data, hashlib.sha256(raw).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fetch',action='store_true',help='Download missing public Binance spot history')
    p.add_argument('--check-only',action='store_true')
    args = p.parse_args()
    results = {}
    for symbol in SYMBOLS:
        df,digest = history(symbol,args.fetch)
        print(symbol,len(df),df.index[0],df.index[-1],digest,flush=True)
        if args.check_only:
            continue
        from engine.evidence_trial import evaluate
        results[symbol] = dict(sha256=digest,start=str(df.index[0]),end_open=str(df.index[-1]),
                               normal=evaluate(df,cost_bps=15),stress=evaluate(df,cost_bps=30))
    if results:
        OUTPUT.mkdir(parents=True,exist_ok=True)
        report = dict(source=SOURCE, quote_currency="USDT",interval="4h",bars=COUNT,
                      scope="Historical diagnostic only. No live orders, parameter selection or forward proof.",results=results)
        (OUTPUT/'trial.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
