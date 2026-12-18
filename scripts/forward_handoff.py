"""Offline transfer of the registered forward ledger only."""
import argparse
from contextlib import closing, contextmanager
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import forward_worker as worker
from engine import forward_collector as collector, validation

DB = 'validation.db'
TABLES = ('strategies', 'decisions', 'outcomes')


def require(ok):
    if not ok:
        raise ValueError('Unsafe path, incompatible ledger or damaged snapshot')


def regular(path, private=False):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
    if private:
        require(info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o600)


def standalone(path):
    regular(path, private=True)
    for ext in ('-wal', '-shm', '-journal'):
        require(not os.path.lexists(str(path) + ext))


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


@contextmanager
def locked():
    require(not worker.data.DEMO)
    root = Path(os.environ.get('QUANT_FORWARD_DIR') or worker.config.STATE)
    require(root.is_dir() and not root.is_symlink())
    lock = root / 'forward.lock'
    if os.path.lexists(lock):
        regular(lock)
    with worker.exclusive():
        yield root / DB


@contextmanager
def clean_database(directory):
    # Single-threaded CLI. Use the engine's actual DDL, never source SQL.
    key = 'QUANT_FORWARD_DIR'
    previous = os.environ.get(key)
    os.environ[key] = str(directory)
    try:
        with validation._db() as db:
            yield db
    finally:
        if previous is None:
            del os.environ[key]
        else:
            os.environ[key] = previous


def schema(db):
    return [tuple(row) for row in db.execute(
        'SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY name')]


def check_rows(db):
    expected = {}
    for symbol in collector.CHANGES:
        parent = None
        for spec in collector.specifications(symbol):
            sid = validation.version_hash(asdict(spec))
            expected[sid] = (symbol, spec, parent)
            parent = sid
    registered = {}
    for sid, stamp, role, parent, raw in db.execute('SELECT * FROM strategies'):
        symbol, spec, ref = expected[sid]
        require(parent == ref and role == ('challenger' if ref else 'champion')
                and raw == validation._json(asdict(spec))
                and math.isfinite(stamp) and spec.selection_end <= stamp <= time.time())
        registered[sid] = stamp
    require(registered.keys() == expected.keys())

    pairs = {}
    for did, sid, opportunity, created, raw, recorded, outcome, checksum in db.execute(
            '''SELECT d.*, o.created,o.snapshot,o.hash FROM decisions d
               LEFT JOIN outcomes o ON o.decision_id=d.id'''):
        symbol, spec, parent = expected[sid]
        snap = json.loads(raw)
        d = snap['decision']
        event = d['observed_at']
        slot = d['inputs']['slot']
        anchor = max(registered[key] for key, trial in expected.items() if trial[0] == symbol)
        require(raw == validation._json(snap) and set(snap) == {'created_at', 'decision'}
                and set(d['inputs']) == {'slot', 'quote', 'history_hash', 'available_at',
                                         'bar_close', 'factors', 'regime'})
        require(type(slot) is int and slot >= 0 and validation.version_hash(snap) == did
                and snap['created_at'] == created and anchor <= event <= created <= time.time()
                and anchor + slot * collector.PERIOD <= created
                <= anchor + slot * collector.PERIOD + collector.WINDOW
                and d['strategy_id'] == sid and d['symbol'] == symbol and d['asset'] == spec.asset
                and d['side'] in ('LONG', 'NO_TRADE') and d['price'] > 0
                and d['target_at'] == created + spec.horizon_seconds
                and d['versions'] == dict(policy=spec.policy_version, model=spec.model_version,
                                          data=d['inputs']['history_hash'])
                and opportunity == validation.version_hash(
                    [symbol, spec.asset, event, event + spec.horizon_seconds]))
        exit_data = None
        if outcome is not None:
            result = json.loads(outcome)
            require(outcome == validation._json(result) and validation.version_hash(result) == checksum
                    and result['status'] in ('resolved', 'excluded')
                    and d['target_at'] <= result['evidence']['received_at'] <= recorded <= time.time())
            exit_data = [result[k] for k in ('status', 'price', 'observed_at', 'evidence', 'reason')]
        pair = pairs.setdefault((symbol, slot), {})
        require(parent not in pair)
        pair[parent] = (opportunity, d['price'], d['inputs'], exit_data)
    pending = set()
    for (symbol, slot), pair in pairs.items():
        require(len(pair) == 2 and all(value == pair[None] for value in pair.values()))
        if pair[None][-1] is None:
            require(symbol not in pending)
            pending.add(symbol)
    return dict(strategies=len(registered), pairs=len(pairs), pending_pairs=len(pending))


def inspect_db(path, reference, copy=False):
    uri = path.resolve().as_uri() + '?mode=ro' + ('' if copy else '&immutable=1')
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('BEGIN')
        require(schema(db) == schema(reference))
        require(db.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
                and db.execute('PRAGMA foreign_key_check').fetchone() is None)
        counts = check_rows(db)
        if copy:
            for table in TABLES:
                rows = db.execute(f'SELECT * FROM {table} ORDER BY rowid')
                params = ','.join('?' for _ in rows.description)
                reference.executemany(f'INSERT INTO {table} VALUES ({params})', rows)
        return counts


def verify(path, sha256):
    require(not worker.data.DEMO)
    standalone(path)
    require(digest(path) == sha256)
    with tempfile.TemporaryDirectory() as tmp, clean_database(tmp) as reference:
        counts = inspect_db(path, reference)
    return dict(sha256=sha256, **counts)


def publish(stage, target, sha256):
    with stage.open('rb') as handle:
        os.fsync(handle.fileno())
    report = verify(stage, sha256)
    os.link(stage, target)  # Atomic, never replaces an existing name.
    stage.unlink()
    try:
        require(verify(target, sha256) == report)
    except Exception:
        target.unlink()
        raise
    return report


def export(target):
    with locked() as source:
        regular(source)
        require(not os.path.lexists(target) and target.parent.resolve() != source.parent.resolve())
        worker.preflight()
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp) / DB
            stage.touch(mode=0o600)
            with clean_database(tmp) as db:
                inspect_db(source, db, copy=True)
            return publish(stage, target, digest(stage))


def restore(snapshot, sha256):
    with locked() as target:
        require(all(p.name == 'forward.lock' for p in target.parent.iterdir()))
        verify(snapshot, sha256)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp) / DB
            stage.touch(mode=0o600)
            shutil.copyfile(snapshot, stage)
            report = publish(stage, target, sha256)
            try:
                worker.preflight()
            except Exception:
                target.unlink()
                raise
            return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('export', 'verify', 'restore'):
        command = commands.add_parser(action)
        command.add_argument('path', type=Path)
        if action != 'export':
            command.add_argument('--sha256', required=True)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.action == 'export':
            report = export(args.path)
        else:
            report = (verify if args.action == 'verify' else restore)(args.path, args.sha256)
    except Exception:
        parser.exit(1, 'Handoff refused. Check lock, paths, permissions, digest and frozen ledger.\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
