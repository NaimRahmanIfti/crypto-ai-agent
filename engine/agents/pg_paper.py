"""Optional private paper ledger. One writer per desk remains required."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import threading
from ..work_cache import BusyError

from .paper import PaperAgent, COLS
from .. import data


_pool = None
_pool_lock = threading.Lock()


def close_pool():
    global _pool
    with _pool_lock:
        if _pool is not None:
            _pool.close()
            _pool = None


@contextmanager
def connect():
    from psycopg_pool import ConnectionPool, PoolTimeout, TooManyRequests
    global _pool
    with _pool_lock:
        from ..privacy import verify_private_file
        path = Path(os.environ['QUANT_PAPER_DSN_FILE'])
        verify_private_file(path)
        secret = path.read_text().strip()
        if not secret:
            raise ValueError('Empty PostgreSQL connection setting')
        if _pool is None or _pool.conninfo != secret:
            if _pool is not None:
                _pool.close()
            _pool = ConnectionPool(secret, min_size=0,
                                   max_size=max(1, min(32, int(os.getenv('QUANT_PG_POOL_SIZE', '4')))),
                                   max_waiting=32, timeout=2, max_idle=120,
                                   kwargs=dict(connect_timeout=4, options='-c statement_timeout=5000'),
                                   check=ConnectionPool.check_connection, open=True)
        pool = _pool
    try:
        with pool.connection() as db:
            yield db
    except (PoolTimeout, TooManyRequests):
        raise BusyError('Paper storage is busy. Retry shortly.') from None


def verify_role(db):
    count = db.execute("""SELECT count(*) FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
        WHERE n.nspname='private_paper' AND c.relname IN ('owners','trades','settings','equity_marks')
        AND NOT pg_has_role(c.relowner, 'MEMBER')
        AND NOT has_schema_privilege(n.oid, 'CREATE')
        AND c.relforcerowsecurity AND row_security_active(c.oid)
        AND NOT has_table_privilege(c.oid,'DELETE,TRUNCATE')
        AND has_table_privilege(c.oid,'SELECT') AND has_table_privilege(c.oid,'INSERT')
        AND (c.relname NOT IN ('trades','settings') OR has_table_privilege(c.oid,'UPDATE'))
        AND (c.relname NOT IN ('owners','equity_marks') OR NOT has_table_privilege(c.oid,'UPDATE'))""").fetchone()[0]
    if count != 4:
        raise RuntimeError('Paper database requires a restricted runtime role with forced row security')


class PostgresPaper(PaperAgent):
    def __init__(self, key, uid, *, storage):
        super().__init__(storage=storage)
        if data.DEMO or not re.fullmatch('[0-9a-f]{32}', key):
            raise ValueError('Real authenticated workspace required')
        self.key = key
        with self.transaction() as db:
            marker = Path(storage('postgres.active'))
            if not marker.exists() and not Path(storage('paper.db')).exists():
                db.execute('INSERT INTO private_paper.owners VALUES (%s,%s) ON CONFLICT DO NOTHING', (key, uid))
            if db.execute('SELECT user_id FROM private_paper.owners').fetchall() != [(uid,)]:
                raise RuntimeError('Missing or mismatched workspace import')
        marker.touch(mode=0o600, exist_ok=True)

    @contextmanager
    def transaction(self):
        with self._lock, connect() as db:
            db.execute('SET LOCAL search_path = pg_catalog')
            verify_role(db)
            db.execute("SELECT set_config('private_paper.owner_key',%s,true)", (self.key,))
            yield db

    def _db(self):
        raise RuntimeError('SQLite fallback disabled for PostgreSQL workspaces')

    def _rows(self, where='1', args=()):
        # Only internal paper-engine predicates. Values are separately parameterized.
        from psycopg import sql
        if where != '1' and not re.fullmatch(r"[a-zA-Z0-9_?=><! ,()']+", where):
            raise ValueError('Unexpected paper filter')
        clause = 'true' if where == '1' else where.replace('?', '%s')
        query = sql.SQL("""SELECT payload FROM private_paper.trades AS t
            CROSS JOIN LATERAL jsonb_to_record(t.payload) AS r(
            created float8, closed float8, book text, status text, symbol text,
            setup text, asset text, exit_reason text)
            WHERE {} ORDER BY created""").format(sql.SQL(clause))
        with self.transaction() as db:
            records = [r[0] for r in db.execute(query, args)]
        rows = []
        for record in records:
            row = {k: record.get(k) for k in COLS}
            row['plan'] = json.loads(row['plan'] or '{}')
            row['reasons'] = json.loads(row['reasons'] or '[]')
            rows.append(row)
        return rows

    def _save(self, trade):
        row = {k: trade.get(k) for k in COLS}
        row['plan'] = json.dumps(row['plan'] or {}, default=str)
        row['reasons'] = json.dumps(row['reasons'] or [])
        with self.transaction() as db:
            db.execute("""INSERT INTO private_paper.trades VALUES (%s,%s,%s::jsonb)
                       ON CONFLICT(owner_key,id) DO UPDATE SET payload=excluded.payload""",
                       (self.key, row['id'], json.dumps(row, allow_nan=False)))

    def setting(self, key, default=None):
        with self.transaction() as db:
            row = db.execute('SELECT value FROM private_paper.settings WHERE key=%s', (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_setting(self, key, value):
        with self.transaction() as db:
            db.execute("""INSERT INTO private_paper.settings VALUES (%s,%s,%s)
                       ON CONFLICT(owner_key,key) DO UPDATE SET value=excluded.value""",
                       (self.key, key, json.dumps(value)))

    def _mark_at(self, bucket):
        with self.transaction() as db:
            return db.execute('SELECT payload FROM private_paper.equity_marks WHERE t=%s', (bucket,)).fetchone()

    def _store_mark(self, bucket, payload):
        with self.transaction() as db:
            db.execute('INSERT INTO private_paper.equity_marks VALUES (%s,%s,%s) ON CONFLICT DO NOTHING',
                       (self.key, bucket, payload))

    def _all_marks(self):
        with self.transaction() as db:
            return [json.loads(r[0]) for r in db.execute(
                'SELECT payload FROM private_paper.equity_marks ORDER BY t')]

    def _peak_latest(self):
        with self.transaction() as db:
            high = db.execute("""SELECT MAX((payload::jsonb->>'equity')::float8)
                              FROM private_paper.equity_marks WHERE (payload::jsonb->>'complete')::boolean""").fetchone()[0]
            last = db.execute('SELECT payload FROM private_paper.equity_marks ORDER BY t DESC LIMIT 1').fetchone()
            return high, json.loads(last[0]) if last else {}
