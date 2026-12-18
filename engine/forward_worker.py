"""Supervise forward observations without modifying the frozen experiment."""
from contextlib import closing, contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import time

from .agents import config
from . import data, forward_collector as collector, validation

MAX_AGE = 120


def preflight():
    """Fail closed on a missing, damaged or incompatible local ledger."""
    if data.DEMO:
        raise ValueError("Demo mode cannot collect forward evidence")
    path = Path(config.state_path('validation.db')).resolve()
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=5)) as db:
        for symbol in collector.CHANGES:
            ids = [validation.version_hash(validation.asdict(s))
                   for s in collector.specifications(symbol)]
            for key, role, parent in [(ids[0], 'champion', None), (ids[1], 'challenger', ids[0])]:
                row = db.execute('SELECT role, champion_id, spec FROM strategies WHERE id=?', (key,)).fetchone()
                if (not row or row[:2] != (role, parent)
                        or validation.version_hash(json.loads(row[2])) != key):
                    raise ValueError(f'{symbol} frozen trial mismatch. Check code and ledger.')
    return True


@contextmanager
def exclusive():
    """OS releases the lock even after a forced process exit."""
    with open(config.state_path('forward.lock'), 'a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another forward collector is active') from None
        yield


def _publish(payload):
    path = Path(config.state_path('forward-health.json'))
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as f:
        try:
            json.dump(payload, f, allow_nan=False)
            f.flush()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def cycle():
    started = time.time()
    try:
        preflight()
        results = collector.collect()
        # Never publish provider exception text, local paths or account details.
        symbols = {r['symbol']: {k: r[k] for k in ('recorded_pairs', 'missed_windows',
                   'pending_until', 'next_window', 'last_outcome') if k in r}
                   | {'ok': 'error' not in r} for r in results}
        healthy = set(symbols) == set(collector.CHANGES) and all(r['ok'] for r in symbols.values())
        status = 'healthy' if healthy else 'collection_error'
    except Exception as exc:
        _publish(dict(status='blocked', started=started, checked=time.time(), symbols={}))
        raise RuntimeError('Forward worker preflight or collection failed') from exc
    _publish(dict(status=status, started=started, checked=time.time(), symbols=symbols))
    return results


def health():
    try:
        rec = json.loads(Path(config.state_path('forward-health.json')).read_text())
        age = time.time() - rec['checked']
        if not math.isfinite(age) or not 0 <= age <= MAX_AGE:
            return dict(status='stale', healthy=False)
        status = rec['status']
        symbols = rec['symbols']
        if status == 'healthy' and (set(symbols) != set(collector.CHANGES)
                                    or not all(r['ok'] is True for r in symbols.values())):
            status = 'invalid'
        return dict(status=status, healthy=status == 'healthy', checked=rec['checked'],
                    age_seconds=int(age), symbols=symbols)
    except FileNotFoundError:
        return dict(status='missing', healthy=False)
    except (ValueError, OSError, KeyError, TypeError, AttributeError):
        return dict(status='invalid', healthy=False)
