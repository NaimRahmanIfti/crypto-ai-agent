"""Read-only forward audit. Never backfills, resolves or places orders."""
import argparse
import json
import math
from pathlib import Path
import sqlite3
import sys
import time
from contextlib import closing

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from engine import data, forward_collector as collector
from engine.validation import version_hash
from engine.profit_validation import compare

OUT = ROOT/'reports/profitability'
PIN = 'f52ae2e0f14e792eaa300be02b9a7097584d4fd0e04aa5b16e8030fefac115ff'


def protocol():
    rules = json.loads((OUT/'protocol.json').read_text())
    if version_hash(rules)!=PIN:
        raise ValueError('Comparison protocol changed')
    return rules


def read_pairs(path, rules):
    groups = {}
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as db:
        db.execute('BEGIN')
        for sid in rules['ids']:
            stored = db.execute('SELECT spec,role,champion_id FROM strategies WHERE id=?',(sid,)).fetchone()
            if not stored or version_hash(json.loads(stored[0]))!=sid:
                raise ValueError('Frozen trial missing or changed')
            spec = json.loads(stored[0])
            sym = json.loads(spec['rules'])['symbol']
            for did, raw, created, outcome, digest, resolved in db.execute(
                    '''SELECT d.id,d.snapshot,d.created,o.snapshot,o.hash,o.created FROM decisions d
                       LEFT JOIN outcomes o ON o.decision_id=d.id WHERE strategy_id=?''',(sid,)):
                snap = json.loads(raw)
                d = snap['decision']
                o = json.loads(outcome) if outcome else None
                if (version_hash(snap)!=did or snap['created_at']!=created or d['strategy_id']!=sid
                        or d['symbol']!=sym or d['side'] not in ('LONG','NO_TRADE')
                        or d['target_at']!=created+spec['horizon_seconds']
                        or (o and version_hash(o)!=digest)):
                    raise ValueError('Ledger integrity check failed')
                pair = groups.setdefault((sym,d['inputs']['slot']),{})
                if stored[1] in pair:
                    raise ValueError('Duplicate role')
                pair[stored[1]] = dict(d=d, created=created, outcome=o, recorded=resolved, parent=stored[2])
    return groups


def event(pair, start, window=300):
    ms = math.ceil(start*1000)
    trades = data._get(collector.SOURCE+'/aggTrades',dict(symbol=pair,startTime=ms,
                       endTime=ms+window*1000,limit=1),12)
    if not trades:
        raise ValueError('No exchange observation')
    t = trades[0]
    price = float(t['p'])
    if not (ms <= t['T'] <= (start+window)*1000 and math.isfinite(price) and price>0):
        raise ValueError('Invalid observation')
    return dict(id=t['a'],time=t['T']/1000,price=price,received=time.time())


def history_digest(pair, end):
    raw = []
    for boundary in (end-1000*collector.BAR,end):
        batch = data._get(collector.SOURCE+'/klines',dict(symbol=pair,interval='4h',
                          endTime=boundary*1000-1,limit=1000),15)
        raw.extend(x[:6] for x in batch)
    if len(raw)!=2000 or any(r[0]!=(end+(i-2000)*collector.BAR)*1000 for i,r in enumerate(raw)):
        raise ValueError('Invalid historical window')
    return version_hash(raw)


def confirm_trade(pair, timestamp, price, trade_id):
    ms = round(timestamp*1000)
    trades = data._get(collector.SOURCE+'/aggTrades',dict(symbol=pair,startTime=ms,
                       endTime=ms+1,limit=1000),12)
    return any(t['T']==ms and t['f']<=trade_id<=t['l'] and float(t['p'])==price for t in trades)


def observe(group):
    a,b = group['champion'],group['challenger']
    d = a['d']
    source = d['inputs']
    pair = d['symbol']+'USDT'
    target = max(a['d']['target_at'],b['d']['target_at'])
    result = dict(checked=time.time(),history=history_digest(pair,source['bar_close']),
                  first_after_inputs=event(pair,source['available_at']),
                  first_after_record=event(pair,max(a['created'],b['created'])))
    result['entry_confirmed'] = confirm_trade(pair,d['observed_at'],d['price'],source['quote']['trade_id'])
    outcome = a['outcome']
    if outcome and outcome['status']=='resolved':
        result['exit_confirmed'] = confirm_trade(pair,outcome['observed_at'],outcome['price'],
                                                  outcome['evidence']['trade_id'])
    if time.time() >= target:
        result['first_after_target'] = event(pair,target)
    return result


def assess(group, obs):
    a,b = group['champion'],group['challenger']
    d = a['d']
    s = d['inputs']
    x = obs['first_after_inputs']
    start = max(a['created'],b['created'])
    target = max(a['d']['target_at'],b['d']['target_at'])
    entry = obs['first_after_record']
    if b['parent']!=d['strategy_id'] or any(d[k]!=b['d'][k] for k in
            ('symbol','observed_at','price','inputs','regime')):
        raise ValueError('Inconsistent opportunity')
    valid = (obs.get('entry_confirmed') is True and obs['history']==s['history_hash']==d['versions']['data']==b['d']['versions']['data']
             and s['bar_close']<=s['available_at']<=x['time']<=d['observed_at']<=s['quote']['received_at']
             <=min(a['created'],b['created']) and start-s['available_at']<=300
             and start<=entry['time']<=start+300 and x['price']>0 and entry['price']>0)
    status = dict(symbol=d['symbol'],slot=s['slot'],regime=d['regime'],fixed=d['side'],
                  proposed=b['d']['side'],history_matches=obs['history']==s['history_hash'],
                  entry_confirmed=obs.get('entry_confirmed'), valid_inputs=valid,first_event_lag_ms=round(1000*(x['time']-s['available_at']),2),
                  quote_after_first_ms=round(1000*(d['observed_at']-x['time']),2),
                  record_after_quote_ms=round(1000*(start-d['observed_at']),2),
                  post_record_move_bps=round(10000*(entry['price']/d['price']-1),3),
                  first_after_record=entry,target=target)
    outcomes = [a['outcome'],b['outcome']]
    if not all(outcomes):
        status['status'] = 'overdue' if time.time()>target+300 else 'pending'
    elif any(o['status']!='resolved' for o in outcomes):
        status.update(status='excluded',recorded_after_target_s=round(max(a['recorded'],b['recorded'])-target,2))
    else:
        y = obs.get('first_after_target')
        valid = (valid and obs.get('exit_confirmed') is True and y and target<=y['time']<=target+300 and y['price']>0 and
                 all(outcomes[0][k]==outcomes[1][k] for k in ('observed_at','price','evidence')) and
                 all(y['time']<=o['observed_at']<=o['evidence']['received_at']<=r['recorded']
                     <=r['d']['target_at']+300 for o,r in zip(outcomes,(a,b))))
        status['status'] = 'verified' if valid else 'unverified'
        if valid:
            status['exit_after_first_ms'] = round(1000*(outcomes[0]['observed_at']-y['time']),2)
            return status, dict(time=entry['time'],exit_time=y['time'],regime=d['regime'],
                                fixed=d['side']=='LONG',proposed=b['d']['side']=='LONG',
                                **{'return':y['price']/entry['price']-1})
    return status,None


def audit(groups, rules, folder, refresh):
    folder.mkdir(parents=True,exist_ok=True)
    statuses, scores = [], {}
    first = rules['first_slot']
    for (sym,slot),group in sorted(groups.items()):
        if set(group)!={'champion','challenger'}:
            statuses.append(dict(symbol=sym,slot=slot,status='incomplete'))
            continue
        root = folder/f'{sym}-{slot}'
        root.mkdir(exist_ok=True)
        if refresh:
            result = observe(group)
            with (root/f'{time.time_ns()}.json').open('x') as f:
                json.dump(result,f,allow_nan=False)
        versions = [json.loads(p.read_text()) for p in sorted(root.glob('*.json'))]
        if not versions:
            statuses.append(dict(symbol=sym,slot=slot,status='unverified'))
            continue
        status,row = assess(group,versions[-1])
        revisions = any(len({version_hash({k:v for k,v in item[field].items() if k!='received'})
                             for item in versions if field in item})>1
                        for field in ('first_after_inputs','first_after_record','first_after_target'))
        status.update(checks=len(versions),history_versions=sorted({v['history'] for v in versions}),
                      trade_revision=revisions)
        if (revisions or len(status['history_versions'])>1 or
                any(v.get('entry_confirmed') is False or v.get('exit_confirmed') is False for v in versions)):
            status.update(status='revision_review')
            row = None
        statuses.append(status)
        if row and first<=slot<first+rules['slots']:
            scores.setdefault(sym,[]).append(row)
    return dict(protocol=PIN,generated=time.time(),observations=statuses,automatic_promotion=False,
                prospective={s:dict(verified=len(scores.get(s,[])),required=rules['slots'],
                    scenarios={str(cost):compare(scores.get(s,[]),cost,144000,rules['seed'],rules['draws'])
                               for cost in rules['cost_bps']}) for s in ('BTC','ETH')})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--refresh',action='store_true')
    args=p.parse_args()
    if data.DEMO:
        raise SystemExit('Demo observations refused')
    rules=protocol()
    report=audit(read_pairs(ROOT/'state/validation.db',rules),rules,
                 ROOT/'.cache/validation-review/observations',args.refresh)
    (OUT/'observations.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report['prospective']))
