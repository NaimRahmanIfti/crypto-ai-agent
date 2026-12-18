"""Paper account marks and portfolio entry brakes. No broker connectivity."""
import json
import math
from .risk_limits import correlated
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

    def _mark_at(self, bucket):
        return self._marks_db().execute('SELECT payload FROM equity_marks WHERE t=?', (bucket,)).fetchone()

    def _store_mark(self, bucket, payload):
        self._marks_db().execute('INSERT OR IGNORE INTO equity_marks VALUES (?,?)', (bucket, payload))
        self._db().commit()

    def _all_marks(self):
        return [json.loads(r[0]) for r in self._marks_db().execute('SELECT payload FROM equity_marks ORDER BY t')]

    def _peak_latest(self):
        db = self._marks_db()
        high = db.execute("""SELECT MAX(json_extract(payload,'$.equity')) FROM equity_marks
                             WHERE json_extract(payload,'$.complete')=1""").fetchone()[0]
        last = db.execute('SELECT payload FROM equity_marks ORDER BY t DESC LIMIT 1').fetchone()
        return high, json.loads(last[0]) if last else {}

    def mark_equity(self, now=None):
        now=time.time() if now is None else now
        rules=load(); interval=rules['equity_mark_seconds']
        bucket=int(now//interval)*interval
        with self._lock:
            old = self._mark_at(bucket)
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
            balance=self.balance(); unreal=0.; gross=0.; missing=[]; estimated_cost=0.; position_pnl={}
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
                position_pnl[t['id']] = pnl-cost
            voids=len(self._rows("book='account' AND status='VOID'"))
            complete=complete and not voids
            m={'t':bucket,'observed_at':now,'capital':rules['budget'],'balance':balance,
               'equity':round(balance+unreal,2) if complete else None,'unrealized_net':round(unreal,2) if complete else None,
               'complete':complete,'missing_positions':missing,'void_positions':voids,'gross_exposure':round(gross,2),
               'estimated_liquidation_cost':round(estimated_cost,2),
               'position_pnl':position_pnl, 'position_ids': sorted(t['id'] for t in current),
               'quotes':{f'{a}:{s}':q for (s,a),q in quotes.items()},
               'note':'Minute bucket; actual observation and exchange timestamps retained. Net of estimated round-trip and holding costs.'}
            self._store_mark(bucket, json.dumps(m, allow_nan=False))
            return m

    def portfolio_stats(self):
        rules=load()
        with self._lock:
            marks = self._all_marks()
        # Only the most recent uninterrupted complete segment supports return estimates.
        segment=[]
        for m in reversed(marks):
            if not m['complete'] or (segment and segment[-1]['t']-m['t']!=rules['equity_mark_seconds']): break
            segment.append(m)
        segment.reverse()
        metrics=equity_metrics(segment, rules['equity_mark_seconds'],rules['equity_min_returns'],rules['equity_min_span_days'])
        return {'risk_limits': self.entry_limits(), 'latest':marks[-1] if marks else None,'metrics':metrics,'total_marks':len(marks),
                'incomplete_marks':sum(not m['complete'] for m in marks),'evaluated_segment_marks':len(segment),
                'equity':[{'t':m['t'],'s':m['equity']/m['capital'],'b':1.} for m in segment[-2000:]],
                'note':'Statistics use latest continuous complete segment; outages and missing marks remain in history.'}

    def open_exposure(self):
        rows=self._rows("book='account' AND status IN ('OPEN','PENDING')")
        return (sum(t['planned_risk'] or 0 for t in rows),
                sum(t['plan'].get('position_value',0) if t['setup']=='pair_spread' else (t['fill'] or t['entry_plan'])*t['qty'] for t in rows))

    def entry_limits(self, exclude_id=None):
        """Reserve downside to every stop, including outstanding orders."""
        r = load()
        with self._lock:
            rows = [t for t in self._rows("book='account' AND status IN ('OPEN','PENDING')")
                    if t['id'] != exclude_id]
            closed = sorted(self._rows("book='account' AND status='CLOSED'"), key=lambda t: t["closed"])
            balance = peak = r['budget']
            for t in closed:
                balance += t['pnl']
                peak = max(peak, balance)
            high, mark = self._peak_latest()
            peak = max(peak, high or 0)
            day, week = self.realised_pnl()
            void = bool(self._rows("book='account' AND status='VOID'"))
        reason = None
        ids = {t['id'] for t in rows if t['status'] == 'OPEN'}
        marked = set(mark.get('position_ids', []))
        if void:
            reason = 'unresolved account history prevents reliable equity marks'
        elif ids and (not mark.get('complete') or not marked.issubset(ids) or
                      not 0 <= time.time()-mark['observed_at'] <= max(180, r['equity_mark_seconds']*3)):
            reason = 'portfolio mark stale or incomplete'
        reliable = reason is None
        floating = mark['unrealized_net'] if ids and not reason else 0.
        equity = balance + floating
        reserved = sum(t['planned_risk'] or 0 for t in rows)
        unmarked = sum(t['planned_risk'] or 0 for t in rows if t['id'] not in marked)
        # Stop risk is relative to entry. Do not subtract the same floating loss twice.
        downside = min(-reserved, floating - unmarked)
        # Gains on one trade cannot hide another trade already beyond its stop.
        if reliable and ids and mark.get('position_pnl'):
            downside = sum(min(-float(t['planned_risk'] or 0),
                               mark['position_pnl'].get(t['id'], 0)) for t in rows)
        floor = peak * (1 - r['max_drawdown_pct']/100)
        rooms = {'daily loss': day + r['daily_loss_halt'] + downside,
                 'rolling seven-day loss': week + r['weekly_loss_halt'] + downside,
                 'drawdown': balance + downside - floor}
        tightest = min(rooms, key=rooms.get)
        if not reason and rooms[tightest] <= 0:
            reason = tightest + ' limit reached'
        marked_equity = reliable and peak > 0 and (not ids or ids == marked)
        return dict(peak=peak, drawdown=equity/peak-1 if marked_equity else None, reserved=reserved,
                    room=0 if reason else rooms[tightest], binding=tightest, paused=reason,
                    max_drawdown_pct=r['max_drawdown_pct'])

    def portfolio_refusal(self, symbol, asset, side, value, exclude_id=None, *, profile=None, risk=0):
        r = load()
        if not math.isfinite(value) or value <= 0 or not math.isfinite(risk) or risk < 0:
            return 'invalid position value or risk'
        limits = self.entry_limits(exclude_id)
        if limits['paused']:
            return limits['paused'] + ' — new exposure paused'
        if risk > limits['room'] + 1e-9:
            return limits['binding'] + ' budget insufficient for this stop'
        rows = [t for t in self._rows("book='account' AND status IN ('OPEN','PENDING')")
                if t['id'] != exclude_id]
        same = [t for t in rows if t['asset'] == asset and t['symbol'] == symbol]
        if r['block_opposing_positions'] and any(t['side'] != side for t in same):
            return 'opposing position already open for this symbol'
        cluster = [t for t in rows if correlated(profile, t['plan'].get('risk_snapshot'),
                                                  side, t['side'], r['correlation_threshold'])]
        def notional(t):
            if t['setup'] == 'pair_spread':
                return t['plan']['position_value']
            return max(t['fill'] or t['entry_plan'], t.get('last_price') or 0) * t['qty']
        capital = max(0, self.balance())
        for subset, pct, label in [
                (rows, r['max_gross_exposure_pct'], 'gross'),
                ([t for t in rows if t['asset'] == asset], r['max_asset_exposure_pct'], 'asset group'),
                (same, r['max_symbol_exposure_pct'], 'symbol'),
                (cluster, r['max_correlated_exposure_pct'], 'correlated or unknown')]:
            if sum(notional(t) for t in subset) + value > capital * pct/100 + .01:
                return f'{label} exposure limit exceeded'
        return None
