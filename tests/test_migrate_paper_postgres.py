import contextlib
import io
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
import uuid

from scripts import migrate_paper_postgres as importer


A, B = "a" * 32, "b" * 32
DDL = Path(__file__).resolve().parents[1] / "migrations/pg/001_private_paper.sql"


def execute(path, script):
    with contextlib.closing(sqlite3.connect(path)) as db:
        db.executescript(script)


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        execute(self.root / "auth.db", f"""
            CREATE TABLE users(id INTEGER PRIMARY KEY);
            INSERT INTO users VALUES (1),(2);
            CREATE TABLE desk_owners(user_id INTEGER PRIMARY KEY, owner_key TEXT UNIQUE);
            INSERT INTO desk_owners VALUES (1,'{A}'),(2,'{B}');
        """)
        for i, owner in enumerate((A, B)):
            path = self.paper(owner)
            path.parent.mkdir(parents=True)
            execute(path, f"""
                CREATE TABLE trades(id TEXT PRIMARY KEY, pnl, plan, note);
                INSERT INTO trades VALUES ('same',{i + 0.25},'{{}}',NULL);
                CREATE TABLE settings(key TEXT PRIMARY KEY, value TEXT);
                INSERT INTO settings VALUES ('auto','{i}');
                CREATE TABLE equity_marks(t INTEGER PRIMARY KEY, payload TEXT NOT NULL);
                INSERT INTO equity_marks VALUES (10,'{{"balance":{i}}}');
            """)

    def paper(self, owner):
        return self.root / "accounts" / owner / "paper.db"


class Offline(Fixture):
    def test_dry_run_private_only(self):
        (self.root / "paper.db").write_bytes(b"invalid")
        self.paper("c" * 32).parent.mkdir()
        self.paper("c" * 32).write_bytes(b"invalid")
        execute(self.paper(B), "DROP TABLE equity_marks")
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(importer.migrate(self.root),
                         dict(workspaces=2, trades=2, settings=2, equity_marks=1))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(importer.main(["--state-dir", str(self.root), "--dry-run"]), 0)
        self.assertNotIn(A, out.getvalue())
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})

    def test_invalid_mapping(self):
        execute(self.root / "auth.db", "UPDATE desk_owners SET owner_key='../' WHERE user_id=1")
        with self.assertRaises(ValueError):
            importer.migrate(self.root)

    def test_missing_and_symlink(self):
        self.paper(B).unlink()
        with self.assertRaises(ValueError):
            importer.migrate(self.root)
        self.assertFalse(self.paper(B).exists())
        self.paper(B).symlink_to(self.paper(A))
        with self.assertRaises(ValueError):
            importer.migrate(self.root)

    def test_uncheckpointed(self):
        Path(str(self.paper(A)) + "-wal").touch()
        with self.assertRaises(ValueError):
            importer.migrate(self.root)


@unittest.skipUnless(os.environ.get("QUANT_TEST_PG_DSN"), "requires disposable PostgreSQL")
class Postgres(Fixture):
    def setUp(self):
        super().setUp()
        import psycopg
        self.db = psycopg.connect(os.environ["QUANT_TEST_PG_DSN"])
        self.addCleanup(self.db.close)
        self.addCleanup(self.db.rollback)
        # All DDL and imports are inside an outer transaction that never commits.
        self.db.execute(DDL.read_text())
        role = "paper_test_" + uuid.uuid4().hex
        self.db.execute(f"CREATE ROLE {role} NOLOGIN NOSUPERUSER NOBYPASSRLS")
        self.db.execute(f"GRANT USAGE ON SCHEMA private_paper TO {role}")
        self.db.execute(f"GRANT SELECT, INSERT ON ALL TABLES IN SCHEMA private_paper TO {role}")
        self.db.execute(f"SET LOCAL ROLE {role}")

    def select_owner(self, owner):
        self.db.execute("SELECT set_config('private_paper.owner_key', %s, true)", (owner,))

    def test_duplicate_and_isolation(self):
        import psycopg
        self.assertEqual(importer.migrate(self.root, conn=self.db),
                         importer.migrate(self.root, conn=self.db))
        for i, owner in enumerate((A, B)):
            self.select_owner(owner)
            for name in ("owners", *importer.TABLES):
                self.assertEqual(self.db.execute(
                    f"SELECT owner_key FROM private_paper.{name}").fetchall(), [(owner,)])
            self.assertEqual(self.db.execute("SELECT payload FROM private_paper.trades").fetchone(),
                             (dict(id="same", pnl=i + 0.25, plan="{}", note=None),))
            self.assertEqual(self.db.execute("SELECT value FROM private_paper.settings").fetchone(), (str(i),))
        with self.assertRaises(psycopg.errors.InsufficientPrivilege), self.db.transaction():
            self.db.execute("INSERT INTO private_paper.settings VALUES (%s,'other','1')", (A,))
        self.select_owner("")
        self.assertEqual(self.db.execute("SELECT * FROM private_paper.trades").fetchall(), [])

    def test_no_overwrite(self):
        importer.migrate(self.root, conn=self.db)
        execute(self.paper(B), "UPDATE settings SET value='changed'")
        with self.assertRaises(ValueError):
            importer.migrate(self.root, conn=self.db)
        self.select_owner(B)
        self.assertEqual(self.db.execute("SELECT value FROM private_paper.settings").fetchone(), ("1",))

    def test_trade_drift_and_missing_mark(self):
        importer.migrate(self.root, conn=self.db)
        execute(self.paper(A), "UPDATE trades SET pnl=9")
        with self.assertRaises(ValueError):
            importer.migrate(self.root, conn=self.db)
        execute(self.paper(A), "UPDATE trades SET pnl=0.25; DELETE FROM equity_marks")
        with self.assertRaises(ValueError):
            importer.migrate(self.root, conn=self.db)
        self.select_owner(A)
        self.assertEqual(self.db.execute("SELECT payload FROM private_paper.equity_marks").fetchone(),
                         ('{"balance":0}',))

    def test_late_failure_rolls_back_all(self):
        execute(self.paper(B), "DROP TABLE settings")
        with self.assertRaises(ValueError):
            importer.migrate(self.root, conn=self.db)
        self.select_owner(A)
        self.assertEqual(self.db.execute("SELECT * FROM private_paper.owners").fetchall(), [])
