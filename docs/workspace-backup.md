# Offline workspace backup

Stop the server, scheduler and all other writers before backup or restore. Keep
them stopped through completion. The CLI cannot detect running processes or
take a single transaction across databases. Use Python 3.9+ on macOS or Linux.
No app imports, credentials or network access are required.

Run from the repository root. Replace the example paths with local paths under
trusted, existing parent directories. Both output directories must be new and
outside their respective source trees.

```sh
python3 scripts/workspace_backup.py backup /data/state /vault/snapshot-01
python3 scripts/workspace_backup.py verify /vault/snapshot-01
python3 scripts/workspace_backup.py restore /vault/snapshot-01 /data/recovered-01
```

Choose the directory containing both `auth.db` and the private `accounts/`
tree. For demo data this may be `state/demo`. The tool does not follow app
environment overrides. If auth and accounts live in separate roots, this
layout is unsupported. Only root `auth.db` and regular files under `accounts/`
are included. Root scheduler and shared databases, caches and other root
files are excluded. Empty directories are omitted.

SQLite files ending in `.db`, `.sqlite` or `.sqlite3` are copied to private
scratch space with any WAL or rollback journal, then snapshotted using the
SQLite backup API. SQLite sidecars are excluded from the output. Allow extra
disk space for the largest database and its journal. Other files are copied
byte for byte. Symlinks, hard-linked files and special files in the selected
payload are rejected.

Backup verifies the snapshot before reporting success. Verification checks
the file list, SHA-256 digests in `manifest.json`, SQLite integrity and required
session and paper settings tables. Restore verifies first, then copies into a
new directory, deletes all restored login sessions and sets every restored
`paper.db` auto setting to JSON `false`. Users must sign in again. Setup, unused invitation and password reset links are invalidated. Check whether old passwords or disabled accounts need to be revoked again before providing access. Review
open paper trades before explicitly re-enabling auto. The original state and
snapshot remain unchanged. Restore does not switch the app to the new path.

Use only trusted snapshots. Checksums detect accidental damage but cannot
authenticate a replaced manifest. Output is owner-only and **unencrypted**.
Protect backups like the live database, including password hashes, two-factor
secrets, session records and trading history. Use encrypted storage.

A nonzero exit means failure. Never start the app against an incomplete
restore. After an interruption, use a fresh destination and retry from a
verified snapshot. Existing destinations, including empty directories, are
never reused.

Run the isolated synthetic tests with `python3 -IB tests/test_workspace_backup.py -v`.
