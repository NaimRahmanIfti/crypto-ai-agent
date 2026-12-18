# Offline private paper import

This optional tool copies a frozen SQLite snapshot into a dedicated PostgreSQL database. SQLite remains the default. The importer performs no synchronization or automatic cutover.

## Prepare and validate

Stop writers and use a consistent, protected backup with standalone, checkpointed SQLite files. Keep that backup for rollback. Use SQLite 3.37+ and Python 3.10+. Never point this tool at a live directory. Immutable reads ignore locking. WAL and journal sidecars, linked database files and missing mapped ledgers cause failure.

Supply a directory containing `auth.db` and `accounts/<owner_key>/paper.db`. For separately stored authentication data, add `--auth-db /path/to/matching/snapshot/auth.db`. Only use snapshots from the same installation and time.

```sh
python3 scripts/migrate_paper_postgres.py --state-dir /path/to/snapshot --dry-run
```

Dry run is the default. It validates source ownership, layout and record conversion and prints aggregate counts without connecting to PostgreSQL. Check counts against your inventory. It cannot detect target conflicts.

All valid desk_owners mappings, including disabled users, preserve their numeric user ID and opaque workspace key. This grants no login access. The importer skips unmapped directories and the shared paper.db. It copies both trade books as JSONB rows, preserving plan and reasons as serialized strings, settings as original text and optional equity marks as timestamp and original payload text. It excludes credentials, sessions and other application tables. Treat the output and database logs as private.

## Install once and apply

Provision psycopg 3 from requirements-postgres.txt in the import environment. Use an empty isolated database and a separate schema administrator. Run the following with administrator connection settings supplied securely by the environment. Substitute your existing restricted login for paper_import.

```sh
psql -X -v ON_ERROR_STOP=1 -1 -f migrations/pg/001_private_paper.sql
psql -X -v ON_ERROR_STOP=1 <<'SQL'
GRANT USAGE ON SCHEMA private_paper TO paper_import;
GRANT SELECT, INSERT ON ALL TABLES IN SCHEMA private_paper TO paper_import;
SQL
```

Use a non-owner login without superuser, BYPASSRLS, schema modification or inherited write privileges beyond INSERT. Supply its connection through QUANT_PG_DSN, preferably a local libpq service reference. Keep credentials out of arguments, logs and version control. Run with exclusive access to the target.

```sh
python3 scripts/migrate_paper_postgres.py --state-dir /path/to/snapshot --apply
```

The importer requires active forced row security on all four tables. It sets private_paper.owner_key locally inside the transaction for each workspace. Missing context hides rows and wrong-key inserts fail. A trusted importer can select any workspace by setting this variable. Never hand its login or arbitrary SQL access to tenants.

One transaction covers every mapped workspace. New owners are inserted with their records. Existing owners are verified only. The importer compares user IDs and complete key/value sets for each mapped workspace, including empty tables. An identical rerun succeeds. A conflict, additional or missing record, or read failure aborts the batch without overwriting data. Unmapped target owners are outside verification. Compare verified totals with dry run and repeat the same apply command to verify again. If commit status is uncertain, rerun against the identical snapshot.

On failure check snapshot consistency, role and installation first. For changed snapshots or rollback after commit, retain SQLite as authoritative and provision a fresh target or restore the pre-import backup separately. Do not merge conflicting ledgers.

## Optional runtime and recovery

With all writers stopped, verify the import twice. Provision a separate LOGIN role named quant_app with no memberships, ownership, CREATE, elevated attributes or BYPASSRLS. As administrator run

```sh
psql -X -1 -v ON_ERROR_STOP=1 -v runtime_role=quant_app -f migrations/pg/002_runtime_grants.sql
```

Set QUANT_PAPER_DSN_PATH to an absolute file outside the checkout, readable by container UID 10001 only. Use a libpq connection string with sslmode=verify-full and a trusted CA for remote deployments. Run the [pilot](private-pilot.md) with both Compose files on every web command. A fresh database requires schema 001 and runtime grants. Existing SQLite workspaces require the import first. Demo data cannot use this backend.

Only private paper trades, settings and equity marks move. Auth, other personal files, journal and validation stay local. Never share the service credential with users. The trusted server selects the workspace key for each transaction. A compromised service role could set another key. Keep one web process and never start a separate SQLite paper writer. PostgreSQL is authoritative after cutover. A postgres.active file guards each opened workspace against accidental fallback. Preserve it with account files.

For a coordinated backup stop every writer, snapshot the local files, then use an authorized backup identity with full row visibility. Supply credentials via protected libpq settings. Use a fresh encrypted directory and restore only into a new empty database. Set SOURCE_DB and RESTORE_DB to database names. Verify backup hashes before restore.

```sh
set -eu
umask 077
test ! -e paper.dump
pg_dump -Fc --schema=private_paper --no-acl --no-owner --dbname="$SOURCE_DB" -f paper.dump
shasum -a 256 paper.dump > paper.sha256
shasum -a 256 -c paper.sha256
pg_restore --exit-on-error --single-transaction --no-owner --no-privileges --dbname="$RESTORE_DB" paper.dump
psql -X -v ON_ERROR_STOP=1 -d "$RESTORE_DB" -c "UPDATE private_paper.settings SET value='false' WHERE key='auto'"
psql -X -1 -v ON_ERROR_STOP=1 -d "$RESTORE_DB" -v runtime_role=quant_app -f migrations/pg/002_runtime_grants.sql
```

Use an authorized recovery administrator with full row visibility for the update. Verify counts per workspace, settings, balances and marks against the frozen original. Restore matching local files, switch the DSN to the recovered database and test two isolated logins before resuming. Never revert to an old SQLite snapshot after new PostgreSQL writes.

## Full test suite

Run `python -m pip install -r requirements-test-full.txt` and then `python scripts/test_full.py` as a non-root user. This runner creates a temporary cluster with TCP disabled, overrides the test DSN for the process, runs the entire suite, and stops the cluster. Any skipped test fails the run. If the pgserver wheel is unavailable, install pytest and requirements-postgres.txt and set PG_BIN to a local PostgreSQL bin directory containing initdb and pg_ctl.

## Standalone migration tests

Run from the repository root. PostgreSQL cases skip unless QUANT_TEST_PG_DSN points to an empty disposable database with permission to create and assume a test role (a disposable local cluster administrator works). Tests roll back schema, role and fixtures. Use a Unix socket for offline testing.

```sh
python3 -B -m unittest discover -s tests -p test_migrate_paper_postgres.py -v
```
