import gzip
import json
import threading
from types import SimpleNamespace

import pytest
import requests

import server
from engine import data


def test_report_change_and_analysis_identity(tmp_path, monkeypatch):
    path = tmp_path/'report.json'
    monkeypatch.setattr(server, 'REPORT', str(path))
    path.write_text('{"report":1}')
    assert json.loads(server.report_body(False)[0]) == {'report':1}
    path.write_text('{"report":222}')
    assert json.loads(server.report_body(False)[0]) == {'report':222}
    a = {'bars':[1]*900}
    b = {'bars':[2]*900}
    encoded = server.analysis_body(a, True)
    assert encoded is server.analysis_body(a, True)
    assert encoded[1] and json.loads(gzip.decompress(encoded[0])) == a
    assert json.loads(server.analysis_body(a, False)[0]) == a
    assert json.loads(server.analysis_body(b, False)[0]) == b


def test_shared_cooldown_and_release(monkeypatch):
    calls = []
    def upstream(url, **kwargs):
        calls.append(url)
        return SimpleNamespace(status_code=429 if len(calls)==1 else 200, headers={'Retry-After':'30'})
    monkeypatch.setattr(data, '_cooldowns', {})
    monkeypatch.setattr(data, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    now = [10]
    monkeypatch.setattr(data.requests, 'get', upstream)
    with pytest.raises(data.DataError, match='429'):
        data._provider_get('https://one.test/BTC')
    with pytest.raises(data.DataError, match='rate limited'):
        data._provider_get('https://one.test/ETH')
    data._provider_get('https://two.test/ETH')
    now[0] += 30
    data._provider_get('https://one.test/ETH')
    assert len(calls)==3 and data._inflight['one.test']==0


def test_overload_and_recovery(monkeypatch):
    monkeypatch.setenv('QUANT_HTTP_WORKERS','1')
    entered, release = threading.Event(), threading.Event()
    class Handler(server.Handler):
        def do_GET(self):
            entered.set()
            release.wait(5)
            super().do_GET()
    with server.ThreadingHTTPServer(('127.0.0.1',0),Handler) as http:
        thread = threading.Thread(target=http.serve_forever)
        thread.start()
        url = f'http://127.0.0.1:{http.server_port}/livez'
        with requests.Session() as session:
            session.trust_env = False
            first = threading.Thread(target=session.get, args=(url,), kwargs={'timeout':6})
            first.start()
            try:
                assert entered.wait(3)
                response = session.get(url, timeout=3)
                assert response.status_code == 503 and response.headers['Retry-After']=='3'
                release.set()
                first.join()
                assert http.slots.acquire(timeout=2)
                http.slots.release()
                assert session.get(url,timeout=3).json()=={'alive':True}
            finally:
                release.set()
                first.join()
                http.shutdown()
                thread.join()
