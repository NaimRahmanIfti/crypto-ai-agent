"""Forward-only paired observation collector for the frozen 4h spot experiment."""
from dataclasses import asdict
import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from . import data, validation as ledger
from .analyst import report
from .bar_integrity import contiguous_history
from .controlled_learning import blend
from .signals import regime

BAR = 14400
PERIOD = 11 * BAR
WINDOW = 300
SOURCE = 'https://data-api.binance.vision/api/v3'
CHANGES = {'BTC': {'trend': .9}, 'ETH': {'trend': .9, 'structure': .9}}
POLICY = 'spot-swing-forward-v1'


def specifications(symbol):
    root = Path(__file__).parent
    model = ledger.version_hash({name: hashlib.sha256((root/name).read_bytes()).hexdigest()
                                 for name in ('analyst.py', 'controlled_learning.py', 'features.py',
                                              'signals.py', 'forward_collector.py')})
    end = pd.Timestamp('2026-12-15', tz='UTC').timestamp()
    specs = []
    for label, changes in [('fixed', {}), ('proposed', CHANGES[symbol])]:
        specs.append(ledger.StrategySpec(
            name=f'{symbol} 4h swing {label}', asset='crypto', horizon='swing', timeframe='4h',
            horizon_seconds=10*BAR, policy_version=POLICY, model_version=model,
            rules=ledger._json(dict(symbol=symbol, quote='Binance USDT last trade',
                                    bars=2000, long_above=.12, otherwise='NO_TRADE',
                                    changes=changes, cadence=PERIOD, window=WINDOW)),
            training_start=end-9000*BAR, training_end=end-2700*BAR, selection_end=end,
            cost_bps_per_side=15))
    return specs


def register():
    if data.DEMO:
        raise ValueError('Live collection disabled in demo mode')
    for symbol in CHANGES:
        base, candidate = specifications(symbol)
        sid = ledger.register_strategy(base, role='champion')
        ledger.register_strategy(candidate, champion_id=sid)


def inputs(symbol):
    boundary = int(time.time() // BAR) * BAR
    raw = []
    for end in (boundary-1000*BAR, boundary):
        batch = data._get(SOURCE+'/klines', dict(symbol=symbol+'USDT', interval='4h',
                                                endTime=end*1000-1, limit=1000), 8)
        if len(batch) != 1000:
            raise ValueError('Incomplete history')
        raw.extend(row[:6] for row in batch)
    frame = pd.DataFrame(raw, columns=['ts', *data.COLS])
    frame.index = pd.to_datetime(frame.pop('ts'), unit='ms', utc=True)
    df = contiguous_history(frame, data.Instrument(symbol, 'crypto', '4h'), time.time())
    if len(df) != 2000 or df.index[-1].timestamp()+BAR != boundary:
        raise ValueError('Missing latest closed bar or discontinuous history')
    context = report(df, None, dict(action='WAIT', exposure=0, stop=0,
                     take_profit_1=2*float(df.close.iloc[-1])), {}, .5, 'crypto', '4h', 2190, dict(n=0))
    state = regime(df)
    return dict(factors=context['factor_scores'], bar_close=boundary, history_hash=ledger.version_hash(raw),
                regime=state['trend'] + '/' + state['volatility'], available_at=time.time())


def quote(symbol, earliest):
    for _ in range(5):
        trade = data._get(SOURCE+'/trades', dict(symbol=symbol+'USDT', limit=1), 5)[0]
        received = time.time()
        event = trade['time']/1000
        if earliest <= event <= received and received-event <= 30:
            return float(trade['price']), event, dict(source=SOURCE+'/trades', received_at=received,
                                                     trade_id=trade['id'], pair=symbol+'USDT')
        time.sleep(.6)
    raise ValueError('No fresh exchange trade after input availability')


def _pending(db, ids):
    return db.execute("""SELECT d.id, d.snapshot FROM decisions d LEFT JOIN outcomes o
                          ON o.decision_id=d.id WHERE d.strategy_id IN (?,?)
                          AND o.decision_id IS NULL ORDER BY d.created""", ids).fetchall()


def tick(symbol):
    if data.DEMO:
        raise ValueError('Live collection disabled in demo mode')
    specs = specifications(symbol)
    ids = [ledger.version_hash(asdict(spec)) for spec in specs]
    with ledger._db() as db:
        trials = [ledger._strategy(db, sid)[0] for sid in ids]
        if trials[1]['champion_id'] != ids[0]:
            raise ValueError('Unexpected trial pairing')
        anchor = max(t['registered'] for t in trials)
        pending = _pending(db, ids)
        count = db.execute("SELECT count(*) FROM decisions WHERE strategy_id=?", (ids[0],)).fetchone()[0]
    now = time.time()
    slot = int((now-anchor)//PERIOD)
    start = anchor + slot*PERIOD
    status = dict(symbol=symbol, recorded_pairs=count,
                  missed_windows=max(0, slot + int(now > start+WINDOW) - count))
    if pending:
        if len(pending) != 2:
            raise ValueError('Incomplete pair requires review')
        targets = [json.loads(r['snapshot'])['decision']['target_at'] for r in pending]
        if now < max(targets):
            return dict(status, pending_until=max(targets))
        if now > min(targets)+WINDOW:
            price, event, evidence = None, None, dict(source='collector clock', received_at=now)
            outcome, reason = 'excluded', 'Exit observation window missed'
        else:
            price, event, evidence = quote(symbol, max(targets))
            outcome, reason = 'resolved', ''
        with ledger._db() as db:
            db.execute('BEGIN IMMEDIATE')
            if [r['id'] for r in _pending(db, ids)] == [r['id'] for r in pending]:
                for row in pending:
                    ledger._resolve_decision(db, row['id'], price, event, evidence, outcome, reason)
        status['last_outcome'] = outcome
    if now > start+WINDOW:
        return dict(status, next_window=start+PERIOD, missed_windows=max(0, slot+1-count))

    def exists(db):
        return db.execute('SELECT 1 FROM decisions WHERE strategy_id=? AND created>=?',
                          (ids[0], start)).fetchone()

    with ledger._db() as db:
        if exists(db):
            return dict(status, next_window=start+PERIOD)
    info = inputs(symbol)
    if info['bar_close'] != int(start//BAR)*BAR:
        raise ValueError('Decision window crossed a candle boundary')
    price, event, evidence = quote(symbol, info['available_at'])
    info.update(slot=slot, quote=evidence)
    with ledger._db() as db:
        db.execute('BEGIN IMMEDIATE')
        if exists(db):
            return dict(status, next_window=start+PERIOD)
        for sid, spec in zip(ids, specs):
            score = blend(info['factors'], json.loads(spec.rules)['changes'])
            versions = dict(policy=spec.policy_version, model=spec.model_version, data=info['history_hash'])
            ledger._record_decision(db, sid, symbol, 'LONG' if score > .12 else 'NO_TRADE',
                                    price, event, info, versions, info['regime'], f'Swing score {score:.6f}')
        if time.time() > start+WINDOW:
            raise ValueError('Entry deadline passed')
    return dict(status, recorded_pairs=count+1, entry_event=event)


def collect():
    results = []
    for symbol in CHANGES:
        try:
            results.append(tick(symbol))
        except Exception as exc:
            results.append(dict(symbol=symbol, error=str(exc)))
    return results
