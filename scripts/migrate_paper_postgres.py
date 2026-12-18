"""Offline private SQLite paper snapshot import. No application initialization."""
import argparse
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import re
import sqlite3
import sys


# Only these constants are interpolated into SQL.
TABLES = {
    "trades": ("id", "payload"),
    "settings": ("key", "value"),
    "equity_marks": ("t", "payload"),
}
TRADE_COLUMNS = set("""
id signal_id symbol asset side setup timeframe decision book status created order_type
entry_plan stop target qty qty_short planned_risk expected_r p_target opened fill fill_b
closed exit exit_b exit_reason pnl r cost mfe_r mae_r last_price last_checked until
plan reasons note
""".split())


@contextmanager
def snapshot(path):
    if (path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1
            or any(Path(str(path) + suffix).exists() for suffix in ("-wal", "-journal"))):
        raise ValueError("Expected a standalone database")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        yield db


def tables(db):
    return {r[1] for r in db.execute("PRAGMA main.table_list") if r[2] == "table"}


def workspaces(root, auth_db=None):
    root = Path(root).resolve(strict=True)
    accounts = root / "accounts"
    if accounts.is_symlink():
        raise ValueError("Unsafe accounts directory")
    with snapshot(Path(auth_db).absolute() if auth_db else root / "auth.db") as db:
        if not {"desk_owners", "users"} <= tables(db):
            raise ValueError("Missing ownership schema")
        owners = db.execute("""
            SELECT d.owner_key, u.id FROM desk_owners d
            LEFT JOIN users u ON u.id=d.user_id ORDER BY d.owner_key
        """).fetchall()
    keys, users = set(), set()
    for key, uid in owners:
        if (not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key)
                or type(uid) is not int or key in keys or uid in users):
            raise ValueError("Invalid ownership")
        keys.add(key)
        users.add(uid)
    for key, uid in owners:
        folder = accounts / key
        if folder.is_symlink():
            raise ValueError("Unsafe workspace")
        with snapshot(folder / "paper.db") as db:
            yield key, uid, read_paper(db)


def read_paper(db):
    present = tables(db)
    if not {"trades", "settings"} <= present:
        raise ValueError("Incomplete ledger")
    result = {name: {} for name in TABLES}
    for name, (pk, field) in TABLES.items():
        if name == "equity_marks" and name not in present:
            continue
        columns = "*" if name == "trades" else f"{pk}, {field}"
        cursor = db.execute(f"SELECT {columns} FROM {name}")
        names = [desc[0] for desc in cursor.description]
        if name == "trades" and ("id" not in names or not set(names) <= TRADE_COLUMNS):
            raise ValueError("Unexpected trade schema")
        for row in cursor:
            record = dict(zip(names, row))
            key = record[pk]
            if (type(key) is not (int if pk == "t" else str) or key == ""
                    or key in result[name] or any(isinstance(v, str) and "\0" in v for v in row)):
                raise ValueError("Invalid paper record")
            if name == "trades":
                value = json.dumps(record, allow_nan=False, sort_keys=True)
            else:
                value = record[field]
                if value is not None or name == "equity_marks":
                    if not isinstance(value, str):
                        raise ValueError("Expected text")
            result[name][key] = value
    return result


def copy_workspace(conn, owner, uid, data):
    conn.execute("SELECT set_config('private_paper.owner_key', %s, true)", (owner,))
    inserted = conn.execute("""
        INSERT INTO private_paper.owners VALUES (%s,%s)
        ON CONFLICT (owner_key) DO NOTHING RETURNING user_id
    """, (owner, uid)).fetchone()
    if conn.execute("SELECT user_id FROM private_paper.owners").fetchall() != [(uid,)]:
        raise ValueError("Owner mismatch")
    for name, (pk, field) in TABLES.items():
        rows = data[name]
        trade = name == "trades"
        if inserted and rows:
            cast = "::jsonb" if trade else ""
            with conn.cursor() as cur:
                cur.executemany(
                    f"INSERT INTO private_paper.{name} (owner_key,{pk},{field}) "
                    f"VALUES (%s,%s,%s{cast})",
                    ((owner, k, v) for k, v in rows.items()),
                )
        actual = dict(conn.execute(f"SELECT {pk},{field} FROM private_paper.{name}"))
        expected = {k: json.loads(v) for k, v in rows.items()} if trade else rows
        # Python equality alone treats JSON true and 1 as identical.
        if actual != expected or (trade and any(
                isinstance(value, bool)
                for record in actual.values() for value in record.values())):
            raise ValueError("Snapshot mismatch")


def migrate(root, auth_db=None, conn=None):
    counts = dict(workspaces=0, **dict.fromkeys(TABLES, 0))

    def run():
        for owner, uid, data in workspaces(root, auth_db):
            if conn is not None:
                copy_workspace(conn, owner, uid, data)
            counts["workspaces"] += 1
            for name in TABLES:
                counts[name] += len(data[name])

    if conn is None:
        run()
    else:
        with conn.transaction():
            conn.execute("SET LOCAL search_path = pg_catalog")
            if conn.execute("""
                SELECT count(*) FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                WHERE n.nspname='private_paper' AND c.relname IN
                ('owners','trades','settings','equity_marks')
                AND c.relforcerowsecurity AND row_security_active(c.oid)
            """).fetchone()[0] != 4:
                raise ValueError("Require active forced RLS")
            run()
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", required=True, type=Path)
    parser.add_argument("--auth-db", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="validate SQLite only (default)")
    mode.add_argument("--apply", action="store_true", help="use QUANT_PG_DSN")
    args = parser.parse_args(argv)
    try:
        if args.apply:
            import psycopg
            dsn = os.environ.get("QUANT_PG_DSN")
            if not dsn:
                parser.error("Set QUANT_PG_DSN for --apply")
            with psycopg.connect(dsn) as conn:
                counts = migrate(args.state_dir, args.auth_db, conn)
        else:
            counts = migrate(args.state_dir, args.auth_db)
    except Exception as exc:
        print(f"Paper import failed ({type(exc).__name__}). Check snapshot, role and target consistency.",
              file=sys.stderr)
        return 1
    print("Verified" if args.apply else "Dry run", json.dumps(counts, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
