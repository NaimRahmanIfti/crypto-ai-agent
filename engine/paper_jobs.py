"""Durable, minute-bucketed paper scans. Never replay an ambiguous write."""
from contextlib import closing, contextmanager
from contextvars import ContextVar
import secrets
import sqlite3
import time

_guard = ContextVar("paper_guard", default=None)


class Cancelled(Exception):
    pass


def check_permission():
    guard = _guard.get()
    if guard is not None and not guard():
        raise Cancelled("Paper scan permission expired.")


@contextmanager
def permission(guard):
    token = _guard.set(guard)
    try:
        check_permission()
        yield
    finally:
        _guard.reset(token)


class ScanQueue:
    """One scheduled job per workspace per UTC minute, shared across restarts."""
    def __init__(self, path, clock=time.time):
        self.path = path
        self.clock = clock
        with self._transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS scans(
                owner TEXT NOT NULL, slot INTEGER NOT NULL, status TEXT NOT NULL,
                token TEXT, expires REAL, PRIMARY KEY(owner, slot))""")
            db.execute("CREATE INDEX IF NOT EXISTS due ON scans(status, slot)")

    @contextmanager
    def _transaction(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    def schedule(self, owner):
        slot = int(self.clock() // 60)
        with self._transaction() as db:
            return db.execute("""INSERT OR IGNORE INTO scans(owner,slot,status)
                SELECT ?,?, 'queued' WHERE NOT EXISTS
                (SELECT 1 FROM scans WHERE owner=? AND status IN ('running','review','leased','queued'))""",
                (owner, slot, owner)).rowcount == 1

    def claim(self):
        # Only pre-dispatch leases can safely be recycled.
        with self._transaction() as db:
            now = self.clock()
            db.execute("UPDATE scans SET status='review' WHERE status='running' AND expires<=?", (now,))
            db.execute("UPDATE scans SET status='queued' WHERE status='leased' AND expires<=?", (now,))
            db.execute("UPDATE scans SET status='stale' WHERE status='queued' AND slot*60+120<=?", (now,))
            db.execute("DELETE FROM scans WHERE slot<? AND status IN ('done','stale','cancelled')",
                       (int(now // 60) - 7*1440,))
            row = db.execute("SELECT owner,slot FROM scans WHERE status='queued' ORDER BY slot,rowid LIMIT 1").fetchone()
            if not row:
                return None
            token = secrets.token_hex(16)
            db.execute("UPDATE scans SET status='leased',token=?,expires=? WHERE owner=? AND slot=?",
                       (token, now+15, *row))
            return (*row, token)

    def start(self, job):
        with self._transaction() as db:
            now = self.clock()
            return db.execute("""UPDATE scans SET status='running', expires=?
                WHERE owner=? AND slot=? AND token=? AND status='leased'
                AND expires>? AND slot*60+120>?""", (now+900, *job, now, now)).rowcount == 1

    def valid(self, job):
        with closing(sqlite3.connect(self.path)) as db:
            return bool(db.execute("""SELECT 1 FROM scans WHERE owner=? AND slot=? AND token=?
                AND status='running' AND expires>?""", (*job, self.clock())).fetchone())

    def finish(self, job, result):
        if result not in ('done', 'cancelled', 'review'):
            raise ValueError("Invalid job result")
        with self._transaction() as db:
            return db.execute("""UPDATE scans SET status=? WHERE owner=? AND slot=? AND token=?
                AND status='running' AND expires>?""", (result, *job, self.clock())).rowcount == 1

    def status(self, owner):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT slot,status FROM scans WHERE owner=? ORDER BY slot DESC LIMIT 1",
                             (owner,)).fetchone()
            return {"scheduled_at": row[0]*60, "status": row[1]} if row else None

    def acknowledge(self, owner, slot):
        # An explicit acknowledgement releases future slots only.
        with self._transaction() as db:
            return db.execute("""UPDATE scans SET status='acknowledged'
                WHERE owner=? AND slot=? AND status='review'""", (owner,slot)).rowcount == 1
