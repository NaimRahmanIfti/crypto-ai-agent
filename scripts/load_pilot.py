"""Closed-loop authenticated HTTP benchmark. Only loopback and throwaway data."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import secrets
import sys
import tempfile
import threading
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LEVELS = (1, 8, 24, 48)
PATHS = ('auth/me', 'quote?symbol=BTC', 'analyze?symbol=BTC',
         'paper', 'report', 'quote?symbol=SPY&asset=stock')


def stage(base, users, repeats):
    start = threading.Barrier(len(users))
    def client(pair):
        email, token = pair
        rows = []
        with requests.Session() as session:
            session.trust_env = False
            session.cookies.set('qa_session', token)
            start.wait(timeout=10)
            for path in PATHS * repeats:
                t = time.perf_counter()
                try:
                    r = session.get(base + path, timeout=5, allow_redirects=False)
                    status = str(r.status_code)
                    if status == '200':
                        data = r.json()
                        if path == 'auth/me' and data['user']['email'] != email:
                            status = 'identity'
                        if path == 'paper' and data['last_run'] != email:
                            status = 'workspace'
                        if path.startswith('analyze') and len(data['bars']) != 500:
                            status = 'bars'
                        if path.startswith('quote') and data['price'] != (100 if 'BTC' in path else 200):
                            status = 'quote'
                except Exception as exc:
                    status = type(exc).__name__
                rows.append((path.split('?')[0], status, time.perf_counter()-t))
        return rows

    with ThreadPoolExecutor(max_workers=len(users)) as pool:
        t = time.perf_counter()
        rows = [row for batch in pool.map(client, users) for row in batch]
        elapsed = time.perf_counter()-t
    def pct(path, fraction):
        values = sorted(dt for p,s,dt in rows if s=='200' and (path is None or p==path))
        return round(values[math.ceil(len(values)*fraction)-1]*1000, 2) if values else None
    counts = Counter(s for _,s,_ in rows)
    result = dict(clients=len(users), requests=len(rows), status=counts,
                  good_rps=round(counts['200']/elapsed, 1), p50_ms=pct(None,.5),
                  p95_ms=pct(None,.95), p99_ms=pct(None,.99),
                  p95_by_route={p:pct(p,.95) for p in sorted(set(r[0] for r in rows))})
    print(json.dumps(result), flush=True)
    return counts['200'] == len(rows)


def worker_drill(server, base, users, folder):
    """Exercise the real queue and permission gates without executing any strategy."""
    queue = server.paper_jobs.ScanQueue(folder+'/scheduler.db')
    queued = {}
    delay = []
    def simulate(desk):
        delay.append(time.perf_counter()-queued[desk.owner_key])
        time.sleep(.01)

    def drain():
        while server.process_scan(queue, server.WORKSPACES):
            pass

    original = server._scan_paper
    server._scan_paper = simulate
    try:
        for _, token in users:
            desk = server.WORKSPACES.for_user(server.auth.session(token)[0])
            desk.paper.set_setting('auto', True)
            queued[desk.owner_key] = time.perf_counter()
            if not queue.schedule(desk.owner_key):
                raise RuntimeError('Duplicate test job')
        with ThreadPoolExecutor(max_workers=1) as worker:
            future = worker.submit(drain)
            print('Concurrent worker drill', file=sys.stderr)
            ok = stage(base, users, 4)
            future.result()
        states = Counter(queue.status(key)['status'] for key in queued)
        print(json.dumps(dict(jobs=states, p95_queue_ms=round(
            sorted(delay)[math.ceil(.95*len(delay))-1]*1000, 2) if delay else None)))
        return ok and states['done'] == len(users) == len(delay)
    finally:
        server._scan_paper = original


def main(folder):
    os.environ.update(QUANT_STATE_DIR=folder, QUANT_CACHE_DIR=folder+'/cache',
                      QUANT_FORWARD_DIR=folder+'/forward', AUTH_DB=folder+'/auth.db',
                      QUANT_DEMO='0', QUANT_STREAMS='0', QUANT_PAPER_AUTOSTART='0')
    os.environ.pop('QUANT_PAPER_DSN_FILE', None)
    import server
    from engine import auth, data, pipeline
    calls = Counter()
    def quote(inst):
        calls[inst.symbol] += 1
        time.sleep(.02)
        return dict(price=100 if inst.symbol=='BTC' else 200, event_ts=time.time(), source='fixture')
    def model(*args, **kwargs):
        calls['analysis'] += 1
        time.sleep(.04)
        return dict(symbol='BTC', bars=[dict(t=i, o=100+i, h=102+i, l=99+i, c=101+i, v=i*10)
                                       for i in range(500)])
    data._quote_rest = quote
    pipeline._analyze = model
    class Quiet(server.Handler):
        def log_message(self, *args):
            pass
    users = []
    pw = secrets.token_urlsafe(28)+'8!'
    for i in range(max(LEVELS)):
        email = f'pilot{i}@example.test'
        if not i:
            admin = auth.create_admin_local(email, 'Fixture', pw)
        else:
            auth.accept_invite(auth.create_invite(admin,email), 'Fixture', pw)
        token, user = auth.login(email,pw)
        server.WORKSPACES.for_user(user).paper.set_setting('last_run',email)
        users.append((email,token))
    with server.ThreadingHTTPServer(('127.0.0.1',0),Quiet) as http:
        thread = threading.Thread(target=http.serve_forever,daemon=True)
        thread.start()
        try:
            base = f'http://127.0.0.1:{http.server_port}/api/'
            clean = [stage(base,users[:n], 4) for n in LEVELS]
            print(json.dumps(dict(fixture_calls=calls)))
            clean.append(worker_drill(server, base, users, folder))
            return int(not all(clean))
        finally:
            http.shutdown()
            thread.join()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='quant-load-') as tmp:
        sys.exit(main(tmp))
