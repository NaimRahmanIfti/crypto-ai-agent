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
    dt = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if dt.tzinfo is None:
        raise ValueError('Missing timezone')
    return dt.timestamp()


def number(value):
    if isinstance(value, bool) or not math.isfinite(result := float(value)):
        raise ValueError('Invalid number')
    return result


INVALID = (ValueError, TypeError, KeyError, OverflowError, OSError)
COINBASE = 'coinbase-stream'
SILENCE = 30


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

    def _reject(self, source, reason='Invalid market data'):
        with self.lock:
            state = self.states.setdefault(source, {})
            state.update(rejected=state.get('rejected', 0)+1, error=reason)
        return False

    def publish(self, asset, symbol, quote):
        now = self.clock()
        source = quote.get('source') if isinstance(quote, dict) else None
        if not isinstance(source, str) or not source:
            return False
        try:
            price, at = number(quote['price']), number(quote['event_ts'])
            if price <= 0 or not -5 <= now-at <= 30:
                return self._reject(source)
            q = dict(quote, price=price, event_ts=at, received_ts=now, transport='websocket',
                     as_of=datetime.fromtimestamp(at, timezone.utc).isoformat())
            if 'bid' in q or 'ask' in q:
                q['bid'], q['ask'] = number(q['bid']), number(q['ask'])
                if not 0 < q['bid'] <= q['ask']:
                    return self._reject(source)
            if 'volume' in q:
                q['volume'] = number(q['volume'])
                if q['volume'] < 0:
                    return self._reject(source)
        except INVALID:
            return self._reject(source)
        with self.lock:
            previous = self.quotes.get((asset, symbol))
            if previous and at < previous['event_ts']:
                return self._reject(source, 'Out-of-order quote')
            if source == COINBASE and previous and previous.get('reconcile_required'):
                q['reconcile_required'] = True
            self.record(asset, symbol, 'quote', q)
            self.quotes[asset, symbol] = q
            self.state(source, last_message=now, latency_ms=max(0, (now-at)*1000), error=None)
            self.wake.set()
            return True

    def quote(self, asset, symbol, max_age=15):
        with self.lock:
            q = self.quotes.get((asset,symbol))
            if not q or q.get('disconnected'):
                return None
            state = self.states.get(q['source'],{})
            if not state.get('connected') or state.get('last_message') is None or self.clock()-state['last_message'] > SILENCE:
                return None
            if not -5 <= self.clock()-q['event_ts'] <= max_age or q.get('reconcile_required'):
                return None
            return dict(q)

    def coinbase(self, event):
        if not isinstance(event, dict):
            return self._reject(COINBASE)
        kind = event.get('type')
        if kind == 'error':
            self.state(COINBASE, connected=False)
            return self._reject(COINBASE, 'Subscription refused; REST fallback active')
        if kind not in ('ticker', 'heartbeat'):
            return
        product = event.get('product_id')
        if not isinstance(product, str) or not product.endswith('-USD') or len(product) <= 4:
            return self._reject(COINBASE)
        symbol = product[:-4]
        try:
            if kind == 'heartbeat':
                now = self.clock()
                if 'time' in event and not -5 <= now-timestamp(event['time']) <= SILENCE:
                    return self._reject(COINBASE)
                self.state(COINBASE, last_heartbeat=now, last_message=now)
                return
            raw = event['trade_id']
            if not isinstance(raw, (str, int)) or not str(raw).isascii() or not str(raw).isdigit():
                return self._reject(COINBASE)
            trade_id = int(raw)
            q = dict(price=event['price'], event_ts=timestamp(event['time']), source=COINBASE,
                     change_pct=None, bid=event['best_bid'], ask=event['best_ask'],
                     volume=event.get('volume_24h', 0), market='24/7', trade_id=trade_id)
        except INVALID:
            return self._reject(COINBASE)
        with self.lock:
            last = self.trade_ids.get(product)
            if last is not None and trade_id <= last:
                return self._reject(COINBASE, 'Duplicate or backwards trade ID')
            gap = last is not None and trade_id > last+1
            q['reconcile_required'] = gap
            if not self.publish('crypto', symbol, q):
                return
            self.trade_ids[product] = trade_id
            if gap:
                self.state(COINBASE, gaps=self.states[COINBASE].get('gaps', 0)+1)
                self.record('crypto', symbol, 'gap', {'previous_trade_id': last, 'trade_id': trade_id})

    def alpaca(self, event):
        source = 'alpaca-'+os.environ.get('ALPACA_DATA_FEED', 'iex')
        if not isinstance(event, dict):
            return self._reject(source)
        kind, symbol = event.get('T'), event.get('S')
        if kind == 'error':
            self.state(source, connected=False)
            return self._reject(source, 'Stock feed refused; check entitlement/credentials')
        if kind not in ('q', 'b', 'u'):
            return
        if not isinstance(symbol, str) or not symbol.strip():
            return self._reject(source)
        try:
            at = timestamp(event['t'])
            if kind == 'q':
                bid, ask = number(event['bp']), number(event['ap'])
                self.publish('stock', symbol, dict(price=(bid+ask)/2, price_type='bid/ask midpoint',
                    bid=bid, ask=ask, event_ts=at, source=source, change_pct=None,
                    coverage='IEX only' if source.endswith('iex') else 'SIP'))
            else:
                low, high = number(event['l']), number(event['h'])
                if not (0 < low <= number(event['o']) <= high and
                        low <= number(event['c']) <= high and number(event['v']) >= 0):
                    return self._reject(source)
                with self.lock:
                    self.record('stock', symbol, 'bar_revision' if kind == 'u' else 'closed_bar', event)
                    self.state(source, last_message=self.clock())
        except INVALID:
            return self._reject(source)

    def needs_reconciliation(self, asset, symbol):
        with self.lock:
            return bool(self.quotes.get((asset, symbol), {}).get("reconcile_required"))

    def reconciled(self, asset, symbol, quote):
        """A fresh REST snapshot repairs the quote only, never the tick history."""
        if (asset != 'crypto' or not isinstance(quote, dict) or quote.get('source') != 'coinbase'
                or quote.get('transport', 'rest') != 'rest'):
            return
        try:
            at = number(quote['event_ts'])
            if 'price' in quote and number(quote['price']) <= 0:
                return
        except INVALID:
            return
        with self.lock:
            current = self.quotes.get((asset, symbol))
            if (current and current['source'] == COINBASE and current.get('reconcile_required')
                    and current['event_ts'] <= at <= self.clock() and self.clock()-at <= 15):
                self.record(asset, symbol, 'rest_reconciliation', dict(event_ts=at, source='coinbase',
                            scope='quote only; strategy bars fetched separately'))
                current['reconcile_required'] = False

    def status(self):
        with self.lock:
            now = self.clock()
            sources = {}
            for name, state in self.states.items():
                last = state.get('last_message')
                age = None if last is None else max(0, now-last)
                sources[name] = {'latency_ms': None, 'reconnects': 0, 'rejected': 0, **state,
                                 'age_seconds': age, 'stale': age is None or age > SILENCE}
            return {'enabled':self.started,'sources':sources,
                    'quotes':len(self.quotes),'journal':'sampled quote snapshots; gap and bar-revision events',
                    'bar_policy':'Strategy candles use validated REST histories; streaming quote gaps do not manufacture candles.',
                    'stock_feed_configured':bool(os.environ.get('ALPACA_API_KEY') and os.environ.get('ALPACA_SECRET_KEY'))}

    def _disconnect(self, source):
        with self.lock:
            self.state(source, connected=False)
            for q in self.quotes.values():
                if q['source'] == source:
                    q['disconnected'] = True
                    if source == COINBASE:
                        q['reconcile_required'] = True

    @staticmethod
    def _close(ws):
        try:
            ws.close()
        except Exception:
            pass  # A failed close must not prevent shutdown of other sockets.

    def _session(self, source, url, opened, handler, stop):
        import websocket
        import certifi
        import ssl
        done = threading.Event()
        started_at = self.clock()
        connected_at = None

        def disconnect(*args):
            with self.lock:
                if not done.is_set():
                    done.set()
                    if stop is self.stop_event:
                        self._disconnect(source)

        def fail(ws, error):
            with self.lock:
                if done.is_set() or stop.is_set():
                    return
                self.state(source, error=error)
                disconnect()
            self._close(ws)

        def on_open(ws):
            nonlocal connected_at
            with self.lock:
                if not stop.is_set() and not done.is_set():
                    connected_at = self.clock()
                    self.state(source, connected=True, error=None, last_message=None,
                               latency_ms=None, retry_seconds=0)
            if connected_at is None:
                self._close(ws)
                return
            try:
                opened(ws)
            except Exception as exc:
                fail(ws, type(exc).__name__)

        def on_message(ws, raw):
            try:
                messages = json.loads(raw)
            except (ValueError, TypeError, RecursionError):
                if not done.is_set() and not stop.is_set():
                    self._reject(source, 'Malformed JSON')
                return
            for message in messages if isinstance(messages, list) else [messages]:
                with self.lock:
                    if stop.is_set() or done.is_set() or connected_at is None:
                        return
                    if not isinstance(message, dict):
                        self._reject(source)
                        continue
                    try:
                        handler(message, ws)
                    except Exception as exc:
                        self._reject(source, type(exc).__name__)
                        continue
                    if self.states[source].get('connected'):
                        continue
                    disconnect()
                self._close(ws)
                return

        def watchdog():
            # Protocol pongs can continue indefinitely after market data stops.
            while not done.wait(1):
                with self.lock:
                    if stop.is_set() or done.is_set():
                        return
                    last = self.states[source].get('last_message')
                    since = last if last is not None else connected_at
                    if since is None:
                        since = started_at
                    if self.clock()-since <= SILENCE:
                        continue
                    self.state(source, error='Silent feed; reconnecting')
                    disconnect()
                self._close(ws)
                return

        ws = websocket.WebSocketApp(url, on_open=on_open, on_message=on_message,
            on_error=lambda w, e: fail(w, type(e).__name__), on_close=disconnect)
        with self.lock:
            if stop.is_set():
                return False
            self.sockets.append(ws)
        try:
            threading.Thread(target=watchdog, daemon=True).start()
            ws.run_forever(ping_interval=15, ping_timeout=8,
                sslopt={'ca_certs': os.environ.get('SSL_CERT_FILE') or certifi.where(),
                        'cert_reqs': ssl.CERT_REQUIRED, 'check_hostname': True})
            return connected_at is not None and self.clock()-connected_at > 60
        finally:
            if not done.is_set():
                disconnect()
                if not stop.is_set():
                    self._close(ws)
            with self.lock:
                if ws in self.sockets:
                    self.sockets.remove(ws)

    def _run(self, source, url, opened, handler, stop=None):
        stop = self.stop_event if stop is None else stop
        delay = 1
        retry = False
        while not stop.is_set():
            with self.lock:
                if stop.is_set():
                    return
                state = self.states.setdefault(source, {})
                if retry:
                    state['reconnects'] = state.get('reconnects', 0)+1
                state.update(connected=False, last_message=None)
            try:
                stable = self._session(source, url, opened, handler, stop)
            except Exception as exc:
                with self.lock:
                    if stop.is_set():
                        return
                    self.state(source, error=type(exc).__name__)
                stable = False
            with self.lock:
                if stop.is_set():
                    return
                delay = 1 if stable else min(60, delay*2)
                self.state(source, retry_seconds=delay)
            stop.wait(delay+random.random())
            retry = True

    def start(self):
        with self.lock:
            if self.started: return
            self.started=True
            if self.stop_event.is_set():
                self.stop_event = threading.Event()
            stop = self.stop_event
        symbols=[s.strip().upper() for s in os.environ.get('QUANT_STREAM_SYMBOLS','BTC,ETH,SOL').split(',') if s.strip()][:30]
        def coinbase_open(ws):
            ws.send(json.dumps({'type':'subscribe','product_ids':[s+'-USD' for s in symbols],'channels':['ticker','heartbeat']}))
        threading.Thread(target=self._run,args=('coinbase-stream','wss://ws-feed.exchange.coinbase.com',coinbase_open,lambda e,w:self.coinbase(e),stop),daemon=True).start()
        key,secret=os.environ.get('ALPACA_API_KEY'),os.environ.get('ALPACA_SECRET_KEY')
        feed=os.environ.get('ALPACA_DATA_FEED','iex')
        if key and secret and feed in ('iex','sip'):
            stocks=[s.strip().upper() for s in os.environ.get('QUANT_STOCK_STREAM_SYMBOLS','SPY,QQQ,AAPL,MSFT').split(',') if s.strip()][:30]
            def stock_open(ws): ws.send(json.dumps({'action':'auth','key':key,'secret':secret}))
            def stock_message(e,ws):
                if e.get('T')=='success' and e.get('msg')=='authenticated':
                    ws.send(json.dumps({'action':'subscribe','quotes':stocks,'bars':stocks,'updatedBars':stocks}))
                self.alpaca(e)
            threading.Thread(target=self._run,args=('alpaca-'+feed,'wss://stream.data.alpaca.markets/v2/'+feed,stock_open,stock_message,stop),daemon=True).start()

    def stop(self):
        with self.lock:
            self.started = False
            self.stop_event.set()
            sockets, self.sockets = self.sockets, []
            for source in self.states:
                self._disconnect(source)
        for ws in sockets:
            self._close(ws)


HUB=FeedHub()
