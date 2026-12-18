"""Exercise the standalone CLI against disposable, synthetic workspaces."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

CLI = Path(__file__).resolve().parents[1] / "scripts" / "workspace_backup.py"


def sql(path, script):
    with closing(sqlite3.connect(path)) as db:
        db.executescript(script)


def rows(path, query):
    with closing(sqlite3.connect(path)) as db:
        return db.execute(query).fetchall()


class WorkspaceBackupTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.state = self.base / "state"
        self.snap = self.base / "backup"
        self.out = self.base / "restored"
        self.account = Path("accounts") / ("a" * 32)
        self.note = self.account / "journal" / "test.jsonl"
        (self.state / self.note).parent.mkdir(parents=True)
        (self.state / self.note).write_bytes(b'{"test":true}\n')
        sql(self.state / "auth.db", """
            CREATE TABLE sessions(token_hash TEXT);
            INSERT INTO sessions VALUES('synthetic');
            CREATE TABLE users(id INTEGER);
            INSERT INTO users VALUES(7);
        """)
        for key in ("a", "b"):
            folder = self.state / "accounts" / (key * 32)
            folder.mkdir(exist_ok=True)
            sql(folder / "paper.db", """
                CREATE TABLE settings(key TEXT PRIMARY KEY, value TEXT);
                INSERT INTO settings VALUES('auto','true'),('other','42');
                CREATE TABLE trades(id INTEGER);
                INSERT INTO trades VALUES(9);
            """)
        (self.state / "scheduler.db").write_bytes(b"excluded")

    def cli(self, *args, success=True):
        result = subprocess.run([sys.executable, "-I", CLI, *args], cwd=self.base,
                                text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0 if success else 1, result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_round_trip(self):
        self.cli("backup", self.state, self.snap)
        self.cli("verify", self.snap)
        self.cli("restore", self.snap, self.out)
        self.cli("verify", self.snap)
        for root in (self.snap, self.out):
            self.assertFalse((root / "scheduler.db").exists())
            self.assertEqual((root / self.note).read_bytes(), b'{"test":true}\n')
            for path in [root, *root.rglob("*")]:
                self.assertEqual(path.stat().st_mode & 0o077, 0)
        self.assertEqual(rows(self.out / "auth.db", "SELECT * FROM users"), [(7,)])
        self.assertEqual(rows(self.out / "auth.db", "SELECT * FROM sessions"), [])
        for root in (self.state, self.snap, self.out):
            papers = list(root.glob("accounts/*/paper.db"))
            self.assertEqual(len(papers), 2)
            for paper in papers:
                self.assertEqual(rows(paper, "SELECT * FROM trades"), [(9,)])
                self.assertEqual(dict(rows(paper, "SELECT * FROM settings")),
                                 {"other": "42", "auto": "false" if root == self.out else "true"})
            if root != self.out:
                self.assertEqual(rows(root / "auth.db", "SELECT * FROM sessions"), [("synthetic",)])

    def test_wal(self):
        with closing(sqlite3.connect(self.state / "auth.db")) as db:
            db.executescript("PRAGMA journal_mode=WAL; INSERT INTO users VALUES(8);")
            self.cli("backup", self.state, self.snap)
            self.assertEqual(rows(self.snap / "auth.db", "SELECT count(*) FROM users"), [(2,)])
            self.assertFalse(list(self.snap.glob("auth.db-*")))

    def test_no_overwrite_or_nesting(self):
        self.cli("backup", self.state, self.snap)
        self.out.mkdir()
        self.cli("backup", self.state, self.out, success=False)
        self.cli("restore", self.snap, self.out, success=False)
        self.cli("backup", self.state, self.state / "nested", success=False)
        self.cli("restore", self.snap, self.snap / "nested", success=False)

    def test_corruption_and_paths(self):
        self.cli("backup", self.state, self.snap)
        note = self.snap / self.note
        note.write_bytes(b"changed")
        self.cli("verify", self.snap, success=False)
        self.cli("restore", self.snap, self.out, success=False)
        self.assertFalse(self.out.exists())
        note.write_bytes((self.state / self.note).read_bytes())
        manifest = self.snap / "manifest.json"
        data = json.loads(manifest.read_text())
        data["sha256"]["../escape"] = data["sha256"][str(self.note)]
        manifest.write_text(json.dumps(data))
        self.cli("restore", self.snap, self.out, success=False)
        self.assertFalse((self.base / "escape").exists())

    def test_failed_sanitization_removes_partial_restore(self):
        sql(self.state / self.account / "paper.db", """
            CREATE TRIGGER prevent_change BEFORE INSERT ON settings
            BEGIN SELECT RAISE(ABORT, 'blocked'); END;
        """)
        self.cli("backup", self.state, self.snap)
        self.cli("restore", self.snap, self.out, success=False)
        self.assertFalse(self.out.exists())
        self.cli("verify", self.snap)

    def test_missing_and_extra_files(self):
        self.cli("backup", self.state, self.snap)
        (self.snap / "scheduler.db").touch()
        self.cli("verify", self.snap, success=False)
        (self.snap / "scheduler.db").unlink()
        (self.snap / self.note).unlink()
        self.cli("verify", self.snap, success=False)

    def test_links_and_unlisted_files(self):
        link = self.state / self.account / "link"
        link.symlink_to(self.state / "scheduler.db")
        self.cli("backup", self.state, self.snap, success=False)
        self.assertFalse(self.snap.exists())
        link.unlink()
        self.cli("backup", self.state, self.snap)
        extra = self.snap / self.account / "extra"
        extra.touch()
        self.cli("verify", self.snap, success=False)
        extra.unlink()
        note = self.snap / self.note
        note.unlink()
        note.symlink_to(self.state / self.note)
        self.cli("restore", self.snap, self.out, success=False)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
