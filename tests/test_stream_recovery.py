"""Offline feed lifecycle tests using scripted sockets and an in-memory journal."""
import json
import threading
from datetime import datetime, timezone

import pytest
import websocket

from engine.feeds import FeedHub

SOURCE = 'coinbase-stream'


def iso(at):
    return datetime.fromtimestamp(at, timezone.utc).isoformat()


def tick(n, at=1000, **fields):
    return dict(dict(type='ticker', product_id='BTC-USD', time=iso(at), trade_id=n,
                     price='100', best_bid='99', best_ask='101'), **fields)


@pytest.fixture
def hub(monkeypatch):
    monkeypatch.delenv('ALPACA_API_KEY', raising=False)
    monkeypatch.setenv('ALPACA_DATA_FEED', 'iex')
    monkeypatch.setenv('QUANT_STREAM_SYMBOLS', 'BTC')
    feed = FeedHub(':memory:', clock=lambda: feed.now)
    feed.now = 1000.
    feed.state(SOURCE, connected=True)
    yield feed
    feed.stop()


def test_invalid_ticks_do_not_change_sequence_or_health(hub):
    hub.coinbase(tick(1, 999.75))
    hub.now += 2
    bad = [tick(1), tick(5, 999), tick(5, 900), tick(5, 1020), tick(2.5),
           tick(4, price=True), tick(4, best_bid='102'), tick(4, best_ask='inf'),
           tick(4, volume_24h='nan'), tick(4, price='-1'), tick(4, time='bad')]
    for event in bad:
        hub.coinbase(event)
    state = hub.status()['sources'][SOURCE]
    assert state['latency_ms'] == 250
    assert state['age_seconds'] == 2
    assert state['rejected'] == len(bad)
    assert hub.trade_ids == {'BTC-USD': 1}
    hub.coinbase(tick(2))
    assert hub.quote('crypto', 'BTC')['trade_id'] == 2


def test_gap_requires_current_coinbase_rest_snapshot(hub):
    for n in (1, 3, 4):
        hub.coinbase(tick(n))
    for fields in [dict(source='coinbase-stream'), dict(source='coinbase-other'),
                   dict(source='binance'), dict(transport='websocket'), dict(price=0),
                   *[dict(event_ts=t) for t in (None, 999, 1001, 'inf', 'nan')]]:
        hub.reconciled('crypto', 'BTC', {'source':'coinbase', 'event_ts':1000, **fields})
        assert hub.quote('crypto', 'BTC') is None
    hub.now += 16
    hub.reconciled('crypto', 'BTC', dict(source='coinbase', event_ts=1000))
    hub.coinbase(tick(5, 1016))
    assert hub.quote('crypto', 'BTC') is None
    rest = dict(source='coinbase', transport='rest', event_ts=1016)
    hub.reconciled('crypto', 'BTC', rest)
    hub.reconciled('crypto', 'BTC', rest)
    assert hub.quote('crypto', 'BTC')['trade_id'] == 5
    assert hub.db().execute("SELECT kind FROM events WHERE kind!='quote'").fetchall() == [
        ('gap',), ('rest_reconciliation',)]


class Socket:
    def __init__(self, url, **callbacks):
        self.__dict__.update(callbacks)
        self.closed = threading.Event()
        self.sent = []

    def send(self, raw):
        self.sent.append(json.loads(raw))

    def close(self):
        self.closed.set()
        self.on_close(self, None, None)

    def emit(self, event):
        self.on_message(self, json.dumps(event))


def test_reconnect_backoff_and_late_callbacks(hub, monkeypatch):
    sockets, waits, observations = [], [], []

    class Script(Socket):
        def run_forever(self, **kwargs):
            sockets.append(self)
            self.on_open(self)
            if len(sockets) == 1:
                self.emit(tick(1))
                self.on_error(self, RuntimeError('sensitive'))
                return
            sockets[0].emit(tick(99))
            self.on_message(self, '{')
            self.emit([None, tick(3)])
            observations.append(hub.quote('crypto', 'BTC'))
            hub.reconciled('crypto', 'BTC', dict(source='coinbase', event_ts=1000))
            observations.append(hub.quote('crypto', 'BTC'))
            hub.stop()

    monkeypatch.setattr(websocket, 'WebSocketApp', Script)
    monkeypatch.setattr(hub.stop_event, 'wait', waits.append)
    hub._run(SOURCE, 'mock', lambda ws: None, lambda e, ws: hub.coinbase(e))
    assert len(waits) == 1 and 2 <= waits[0] <= 3
    assert observations[0] is None and observations[1]['trade_id'] == 3
    state = hub.status()['sources'][SOURCE]
    assert state['reconnects'] == state['gaps'] == 1
    assert state['rejected'] == 2
    assert not state['connected'] and not hub.sockets


def test_silent_socket_and_restart(hub, monkeypatch):
    sockets = []
    ready = threading.Event()

    class Silent(Socket):
        def run_forever(self, **kwargs):
            sockets.append(self)
            self.on_open(self)
            ready.set()
            self.closed.wait(5)

    monkeypatch.setattr(websocket, 'WebSocketApp', Silent)
    hub.start()
    hub.start()
    assert ready.wait(2)
    assert sockets[0].sent[0]['product_ids'] == ['BTC-USD']
    hub.now += 31
    sockets[0].emit(tick(2, price='NaN'))
    assert sockets[0].closed.wait(3)
    assert hub.status()['sources'][SOURCE]['stale']
    hub.stop()
    ready.clear()
    hub.start()
    assert ready.wait(2)
    assert len(sockets) == 2
    sockets[1].emit(dict(type='error'))
    assert sockets[1].closed.is_set()
    hub.stop()
    assert not hub.status()['enabled']


def test_stock_recovery_needs_new_valid_quote(hub):
    source = 'alpaca-iex'
    hub.state(source, connected=True)
    event = dict(T='q', S='ABC', bp=99, ap=101, t=iso(999))
    hub.alpaca(event)
    hub._disconnect(source)
    hub.state(source, connected=True)
    hub.alpaca(dict(event, ap=float('nan')))
    assert hub.quote('stock', 'ABC') is None
    hub.alpaca(dict(event, t=iso(1000)))
    assert hub.quote('stock', 'ABC')['price'] == 100
    assert hub.status()['sources'][source]['rejected'] == 1


def test_run_failure_closes_socket_and_stop_interrupts_retry(hub, monkeypatch):
    sockets = []

    class Broken(Socket):
        def run_forever(self, **kwargs):
            sockets.append(self)
            self.on_open(self)
            self.emit(tick(1))
            raise ConnectionError('private detail')

    monkeypatch.setattr(websocket, 'WebSocketApp', Broken)
    monkeypatch.setattr(hub.stop_event, 'wait', lambda seconds: hub.stop())
    hub._run(SOURCE, 'mock', lambda ws: None, lambda e, ws: hub.coinbase(e))
    assert sockets[0].closed.is_set() and not hub.sockets
    assert hub.quote('crypto', 'BTC') is None
    state = hub.status()['sources'][SOURCE]
    assert state['error'] == 'ConnectionError'
    assert not state['connected'] and state['reconnects'] == 0
