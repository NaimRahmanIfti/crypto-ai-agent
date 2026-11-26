"""Read-only streaming quotes. Exchange candles remain authoritative for strategy bars.

Ticker sequences are not contiguous order-book sequences. We detect backwards
messages and missing trade IDs, invalidate continuity, and use REST reconciliation.
This is a quote journal, not a complete historical tick/order-book archive.
"""
from __future__ import annotations
import json
import math
import os
import random
import sqlite3
import threading
import time
from datetime import datetime, timezone


def timestamp(value):
    return datetime.fromisoformat(str(value).replace('Z','+00:00')).timestamp()


class FeedHub:
    def __init__(self, path=None, clock=time.time):
        self.path, self.clock = path, clock
        self.lock = threading.RLock()
        self.quotes, self.states, self.trade_ids = {}, {}, {}
        self.stop_event = threading.Event()
        self.wake = threading.Event()
        self.started = False
        self.sockets = []
        self._db = None
        self._saved = {}

    def db(self):
        if self._db is None:
            from .agents.config import state_path
            path = self.path or state_path('feed_events.db')
            self._db = sqlite3.connect(path, check_same_thread=False)
            self._db.execute('PRAGMA journal_mode=WAL')
            self._db.execute('CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, received REAL, asset TEXT, symbol TEXT, kind TEXT, payload TEXT)')
            self._db.commit()
        return self._db

    def state(self, source, **fields):
        with self.lock:
            self.states.setdefault(source, {}).update(fields)

    def record(self, asset, symbol, kind, payload):
        # Quote snapshots at most once per second/symbol; disclose sampling explicitly.
        now = self.clock()
        key = (asset,symbol,kind)
        if kind == 'quote' and now-self._saved.get(key,0) < 1:
            return
        self.db().execute('INSERT INTO events(received,asset,symbol,kind,payload) VALUES(?,?,?,?,?)',
                          (now,asset,symbol,kind,json.dumps(payload,allow_nan=False)))
        self.db().commit()
        self._saved[key] = now

    def publish(self, asset, symbol, quote):
        now = self.clock()
        try:
            price, at = float(quote['price']), float(quote['event_ts'])
            if not math.isfinite(price) or price<=0 or not math.isfinite(at) or not -5<=now-at<=30:
                return False
        except (TypeError, ValueError, KeyError):
            return False
        with self.lock:
            previous = self.quotes.get((asset,symbol))
            if previous and at < previous['event_ts']:
                return False
            q = dict(quote,received_ts=now,transport='websocket',as_of=datetime.fromtimestamp(at,timezone.utc).isoformat())
            self.quotes[(asset,symbol)] = q
            self.record(asset,symbol,'quote',q)
            self.wake.set()
            return True

    def quote(self, asset, symbol, max_age=15):
        with self.lock:
            q = self.quotes.get((asset,symbol))
            if not q:
                return None
            state = self.states.get(q['source'],{})
            if not state.get('connected') or self.clock()-state.get('last_message',0)>30:
                return None
            if self.clock()-q['event_ts']>max_age or q.get('reconcile_required'):
                return None
            return dict(q)

    def coinbase(self, event):
        source='coinbase-stream'
        now=self.clock()
        self.state(source,last_message=now)
        kind=event.get('type')
        if kind=='error':
            self.state(source,error='Subscription refused; REST fallback active')
            return
        product=event.get('product_id','')
        if not product.endswith('-USD'):
            return
        symbol=product[:-4]
        if kind=='heartbeat':
            self.state(source,last_heartbeat=now)
            # A heartbeat may beat its ticker over the wire. Do not infer a gap from this alone.
            return
        if kind!='ticker':
            return
        try:
            trade_id=int(event['trade_id']); at=timestamp(event['time'])
            with self.lock:
                last=self.trade_ids.get(product)
                if last is not None and trade_id<=last:
                    return
                gap=last is not None and trade_id>last+1
                self.trade_ids[product]=trade_id
                if gap:
                    self.record('crypto',symbol,'gap',{'previous_trade_id':last,'trade_id':trade_id})
                    self.state(source,gaps=self.states.get(source,{}).get('gaps',0)+1)
                q={'price':float(event['price']),'event_ts':at,'source':source,'change_pct':None,
                   'bid':float(event['best_bid']),'ask':float(event['best_ask']),
                   'volume':float(event.get('volume_24h',0)),'market':'24/7','trade_id':trade_id,
                   'reconcile_required':gap or self.quotes.get(('crypto',symbol),{}).get('reconcile_required',False)}
                self.publish('crypto',symbol,q)
        except (ValueError,TypeError,KeyError):
            self.state(source,error='Malformed ticker ignored')

    def alpaca(self, event):
        source='alpaca-'+os.environ.get('ALPACA_DATA_FEED','iex')
        self.state(source,last_message=self.clock())
        kind=event.get('T'); symbol=event.get('S')
        if kind=='error':
            self.state(source,error='Stock feed refused; check entitlement/credentials',connected=False)
        elif kind=='q' and symbol:
            try:
                bid,ask=float(event['bp']),float(event['ap'])
                if bid<=0 or ask<bid: return
                self.publish('stock',symbol,{'price':(bid+ask)/2,'price_type':'bid/ask midpoint',
                    'bid':bid,'ask':ask,'event_ts':timestamp(event['t']),'source':source,'change_pct':None,
                    'coverage':'IEX only' if source.endswith('iex') else 'SIP'})
            except (KeyError,ValueError,TypeError):
                self.state(source,error='Malformed stock quote ignored')
        elif kind in ('b','u') and symbol:
            with self.lock:
                self.record('stock',symbol,'bar_revision' if kind=='u' else 'closed_bar',event)

    def reconciled(self, asset, symbol, quote):
        """Only a same-venue fresh REST quote clears the quote gap; never restores tick/bar history."""
        with self.lock:
            current=self.quotes.get((asset,symbol))
            if (current and str(quote.get('source', '')).startswith('coinbase')
                    and current['source'] == 'coinbase-stream'
                    and quote.get('event_ts',0)>=current['event_ts']):
                current['reconcile_required']=False
                self.record(asset,symbol,'rest_reconciliation',{'event_ts':quote['event_ts'],'source':quote.get('source'),
                                                             'scope':'quote only; strategy bars fetched separately'})

    def status(self):
        with self.lock:
            now=self.clock()
            return {'enabled':self.started,'sources':{k:{**v,'stale':now-v.get('last_message',0)>30} for k,v in self.states.items()},
                    'quotes':len(self.quotes),'journal':'sampled quote snapshots; gap and bar-revision events',
                    'bar_policy':'Strategy candles use validated REST histories; streaming quote gaps do not manufacture candles.',
                    'stock_feed_configured':bool(os.environ.get('ALPACA_API_KEY') and os.environ.get('ALPACA_SECRET_KEY'))}

    def _run(self, source, url, opened, handler):
        import websocket
        import certifi
        import ssl
        delay=1
        while not self.stop_event.is_set():
            self.state(source,connected=False)
            connected_at=[0.]
            def on_open(ws):
                connected_at[0]=self.clock()
                self.state(source,connected=True,error=None,last_message=self.clock())
                if source=='coinbase-stream':
                    with self.lock:
                        self.trade_ids.clear()
                opened(ws)
            def on_message(ws, raw):
                try:
                    messages=json.loads(raw)
                    for message in messages if isinstance(messages,list) else [messages]:
                        handler(message,ws)
                except Exception as e:
                    self.state(source,error=f'Message rejected: {type(e).__name__}')
            ws=websocket.WebSocketApp(url,on_open=on_open,on_message=on_message,
                on_error=lambda w,e:self.state(source,error=type(e).__name__),
                on_close=lambda *a:self.state(source,connected=False))
            self.sockets.append(ws)
            try:
                ws.run_forever(ping_interval=15, ping_timeout=8,
                    sslopt={'ca_certs': os.environ.get('SSL_CERT_FILE') or certifi.where(),
                            'cert_reqs': ssl.CERT_REQUIRED, 'check_hostname': True})
            except Exception as e:
                self.state(source,error=type(e).__name__)
            finally:
                self.sockets.remove(ws)
                with self.lock:
                    for q in self.quotes.values():
                        if q['source']==source: q['reconcile_required']=True
                self.state(source,connected=False)
            delay=1 if connected_at[0] and self.clock()-connected_at[0]>60 else min(60,delay*2)
            self.state(source,retry_seconds=delay)
            self.stop_event.wait(delay+random.random())

    def start(self):
        with self.lock:
            if self.started: return
            self.started=True
        symbols=[s.strip().upper() for s in os.environ.get('QUANT_STREAM_SYMBOLS','BTC,ETH,SOL').split(',') if s.strip()][:30]
        def coinbase_open(ws):
            ws.send(json.dumps({'type':'subscribe','product_ids':[s+'-USD' for s in symbols],'channels':['ticker','heartbeat']}))
        threading.Thread(target=self._run,args=('coinbase-stream','wss://ws-feed.exchange.coinbase.com',coinbase_open,lambda e,w:self.coinbase(e)),daemon=True).start()
        key,secret=os.environ.get('ALPACA_API_KEY'),os.environ.get('ALPACA_SECRET_KEY')
        feed=os.environ.get('ALPACA_DATA_FEED','iex')
        if key and secret and feed in ('iex','sip'):
            stocks=[s.strip().upper() for s in os.environ.get('QUANT_STOCK_STREAM_SYMBOLS','SPY,QQQ,AAPL,MSFT').split(',') if s.strip()][:30]
            def stock_open(ws): ws.send(json.dumps({'action':'auth','key':key,'secret':secret}))
            def stock_message(e,ws):
                if e.get('T')=='success' and e.get('msg')=='authenticated':
                    ws.send(json.dumps({'action':'subscribe','quotes':stocks,'bars':stocks,'updatedBars':stocks}))
                self.alpaca(e)
            threading.Thread(target=self._run,args=('alpaca-'+feed,'wss://stream.data.alpaca.markets/v2/'+feed,stock_open,stock_message),daemon=True).start()

    def stop(self):
        self.stop_event.set()
        for ws in list(self.sockets): ws.close()


HUB=FeedHub()
