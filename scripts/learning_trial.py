"""Replay technical swing factors on verified BTC and ETH snapshots."""
import json
import numpy as np
from evidence_trial import OUTPUT, SYMBOLS, history
from engine.analyst import report
from engine.controlled_learning import review, TRAIN, TEST


def observations(df, stop=6300 + 11*TEST):
    rows = []
    # Anchor the first test decision at the beginning of the prior evaluation window.
    for i in range(6300 - 11*TRAIN, stop, 11):
        snapshot = df.iloc[:i+1]
        context = report(snapshot, None, dict(action='WAIT', exposure=0, stop=0,
                         take_profit_1=2*float(snapshot.close.iloc[-1])),
                         {}, .5, 'crypto', '4h', 2190, dict(n=0))
        rows.append(dict(start=i, end=i+10, known=i+10, factors=context['factor_scores'],
                         ret=float(np.log(df.close.iloc[i+10]/df.close.iloc[i]))))
    return rows


def replay(df):
    return review(observations(df))


if __name__ == '__main__':
    prior = json.loads((OUTPUT/'trial.json').read_text())
    results = {}
    for symbol in SYMBOLS:
        bars, digest = history(symbol, False)
        if digest != prior['results'][symbol]['sha256']:
            raise ValueError('Historical data changed')
        results[symbol] = dict(sha256=digest, **replay(bars))
    (OUTPUT/'learning.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
