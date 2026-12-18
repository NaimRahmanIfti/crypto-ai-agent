"""Check real market access without opening a ledger or placing orders."""
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import forward_collector as collector


def check():
    if collector.data.DEMO:
        raise ValueError("Real feed required")
    for symbol in collector.CHANGES:
        snapshot = collector.inputs(symbol)
        price, event, evidence = collector.quote(symbol, snapshot['available_at'])
        if not math.isfinite(price) or price <= 0 or evidence['pair'] != symbol + 'USDT':
            raise ValueError("Invalid quote")
        print(json.dumps(dict(symbol=symbol, closed_bars=2000, last_close=snapshot['bar_close'],
                              quote_age_s=round(evidence['received_at']-event,3),
                              history_hash=snapshot['history_hash'])), flush=True)


if __name__ == '__main__':
    check()
