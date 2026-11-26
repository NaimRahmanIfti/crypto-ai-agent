"""Paper account marks and portfolio entry brakes. No broker connectivity."""
import json
import time
from . import data as D
from .costs import trade_cost
from .performance import equity_metrics
from .agents.config import load


class PortfolioMixin:
    def _marks_db(self):
        db=self._db()
        db.execute('CREATE TABLE IF NOT EXISTS equity_marks (t INTEGER PRIMARY KEY, payload TEXT NOT NULL)')
        for action in ('UPDATE','DELETE'):
            db.execute(f"CREATE TRIGGER IF NOT EXISTS marks_no_{action} BEFORE {action} ON equity_marks BEGIN SELECT RAISE(ABORT,'immutable equity mark'); END")
        return db

    def mark_equity(self, now=None):
        now=time.time() if now is None else now
        rules=load(); interval=rules['equity_mark_seconds']
        bucket=int(now//interval)*interval
        with self._lock:
            old=self._marks_db().execute('SELECT payload FROM equity_marks WHERE t=?',(bucket,)).fetchone()
            if old: return json.loads(old[0])
        opened=self._rows("book='account' AND status='OPEN'")
        symbols={(t['symbol'],t['asset']) for t in opened if t['setup']!='pair_spread'}
        for t in opened:
            if t['setup']=='pair_spread':
                symbols.update((s,t['asset']) for s in (t['plan'].get('legs') or {}).values())
        quotes={}
        for symbol,asset in symbols:
            try:
                q=self.quote_fn(symbol,asset)
                if D.quote_is_fresh(q,asset,rules['max_quote_age_seconds'][asset],now): quotes[(symbol,asset)]=q
            except Exception: pass
        with self._lock:
            current=self._rows("book='account' AND status='OPEN'")
            complete={t['id'] for t in current}=={t['id'] for t in opened}
            balance=self.balance(); unreal=0.; gross=0.; missing=[]; estimated_cost=0.
            for t in current:
                legs=(t['plan'].get('legs') or {})
                symbol=legs.get('long') if t['setup']=='pair_spread' else t['symbol']
                q=quotes.get((symbol,t['asset']))
                qb=quotes.get((legs.get('short'),t['asset'])) if t['setup']=='pair_spread' else None
                if q is None or (t['setup']=='pair_spread' and qb is None):
                    missing.append(t['id']); complete=False; continue
                p=q['price']; pb=qb['price'] if qb else None
                value=t['qty']*p; gross+=value
                pnl=(1 if t['side']=='LONG' else -1)*(p-t['fill'])*t['qty']
                if pb is not None:
                    pnl=(p-t['fill'])*t['qty']-(pb-t['fill_b'])*t['qty_short']; gross+=pb*t['qty_short']
                cost=trade_cost(t,p,now,pb)['total']; unreal+=pnl-cost; estimated_cost+=cost
            voids=len(self._rows("book='account' AND status='VOID'"))
            complete=complete and not voids
            m={'t':bucket,'observed_at':now,'capital':rules['budget'],'balance':balance,
               'equity':round(balance+unreal,2) if complete else None,'unrealized_net':round(unreal,2) if complete else None,
               'complete':complete,'missing_positions':missing,'void_positions':voids,'gross_exposure':round(gross,2),
               'estimated_liquidation_cost':round(estimated_cost,2),
               'position_ids': sorted(t['id'] for t in current),
               'quotes':{f'{a}:{s}':q for (s,a),q in quotes.items()},
               'note':'Minute bucket; actual observation and exchange timestamps retained. Net of estimated round-trip and holding costs.'}
            self._marks_db().execute('INSERT OR IGNORE INTO equity_marks VALUES (?,?)',(bucket,json.dumps(m,allow_nan=False)))
            self._db().commit()
            return m

    def portfolio_stats(self):
        rules=load()
        with self._lock:
            marks=[json.loads(r[0]) for r in self._marks_db().execute('SELECT payload FROM equity_marks ORDER BY t')]
        # Only the most recent uninterrupted complete segment supports return estimates.
        segment=[]
        for m in reversed(marks):
            if not m['complete'] or (segment and segment[-1]['t']-m['t']!=rules['equity_mark_seconds']): break
            segment.append(m)
        segment.reverse()
        metrics=equity_metrics(segment, rules['equity_mark_seconds'],rules['equity_min_returns'],rules['equity_min_span_days'])
        return {'latest':marks[-1] if marks else None,'metrics':metrics,'total_marks':len(marks),
                'incomplete_marks':sum(not m['complete'] for m in marks),'evaluated_segment_marks':len(segment),
                'equity':[{'t':m['t'],'s':m['equity']/m['capital'],'b':1.} for m in segment[-2000:]],
                'note':'Statistics use latest continuous complete segment; outages and missing marks remain in history.'}

    def open_exposure(self):
        rows=self._rows("book='account' AND status IN ('OPEN','PENDING')")
        return (sum(t['planned_risk'] or 0 for t in rows),
                sum(t['plan'].get('position_value',0) if t['setup']=='pair_spread' else (t['fill'] or t['entry_plan'])*t['qty'] for t in rows))

    def portfolio_refusal(self, symbol, asset, side, value, exclude_id=None):
        r=load(); rows=[t for t in self._rows("book='account' AND status IN ('OPEN','PENDING')") if t['id']!=exclude_id]
        for t in rows:
            if r['block_opposing_positions'] and t['symbol']==symbol and t['side']!=side:
                return 'opposing position already open for this symbol'
        val=lambda t:t['plan'].get('position_value',0) if t['setup']=='pair_spread' else (t['fill'] or t['entry_plan'])*t['qty']
        for subset,pct,label in [(rows,r['max_gross_exposure_pct'],'gross'),
            ([t for t in rows if t['asset']==asset],r['max_asset_exposure_pct'],'asset group'),
            ([t for t in rows if t['symbol']==symbol],r['max_symbol_exposure_pct'],'symbol')]:
            if sum(val(t) for t in subset)+value>max(0,self.balance())*pct/100+.01:
                return f'{label} exposure limit exceeded'
        with self._lock:
            latest=self._marks_db().execute('SELECT payload FROM equity_marks ORDER BY t DESC LIMIT 1').fetchone()
        if not rows: return None
        if not latest: return 'portfolio needs a fresh equity mark before adding exposure'
        mark=json.loads(latest[0]); now=time.time()
        if not mark['complete'] or now-mark['observed_at']>max(180,r['equity_mark_seconds']*3):
            return 'portfolio mark stale or incomplete; new exposure paused'
        day,week=self.realised_pnl(); floating=mark['unrealized_net']
        # Reserve planned loss for positions opened since the last complete mark.
        marked=set(mark.get('position_ids', []))
        floating-=sum(t.get('planned_risk') or 0 for t in rows if t['id'] not in marked)
        if day+floating<=-r['daily_loss_halt'] or week+floating<=-r['weekly_loss_halt']:
            return 'marked loss limit reached; new exposure paused'
        return None
