"""Offline, local workspace snapshots. Stop all writers before running."""
import argparse
from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import tempfile

MANIFEST = "manifest.json"
DATABASES = (".db", ".sqlite", ".sqlite3")
SIDECARS = tuple(ext + suffix for ext in DATABASES
                 for suffix in ("-wal", "-shm", "-journal"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def regular(path):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
            "Expected a regular file with one link: " + str(path))


def directory(path):
    require(stat.S_ISDIR(path.lstat().st_mode), "Expected directory: " + str(path))


def walk(folder):
    directory(folder)
    for item in folder.iterdir():
        require("\\" not in item.name and ":" not in item.name, "Unsafe path")
        if stat.S_ISDIR(item.lstat().st_mode):
            yield from walk(item)
        else:
            regular(item)
            yield item


def payload(root):
    regular(root / "auth.db")
    yield root / "auth.db"
    for name in ("validation.db", "journal.db"):
        if os.path.lexists(root / name):
            regular(root / name)
            yield root / name
    accounts = root / "accounts"
    if os.path.lexists(accounts):
        for path in walk(accounts):
            if not path.name.lower().endswith(SIDECARS):
                yield path


@contextmanager
def destination(source, target):
    require(not os.path.lexists(target), "Refusing to overwrite destination")
    parent = target.parent.resolve(strict=True)
    for ancestor in (parent, *parent.parents):
        require(not ancestor.samefile(source), "Destination inside source")
    target.mkdir(mode=0o700)
    try:
        yield
    except BaseException:
        shutil.rmtree(target)
        raise


def copy_file(src, dst):
    with src.open("rb") as reader, dst.open("xb") as writer:
        os.fchmod(writer.fileno(), 0o600)
        shutil.copyfileobj(reader, writer)


def snapshot(src, dst):
    # SQLite may create shared memory or recover a journal even when reading.
    # Open only a scratch copy, rebuilding shared memory from the WAL.
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        scratch = Path(tmp) / "source.db"
        copy_file(src, scratch)
        for suffix in ("-wal", "-journal"):
            side = src.with_name(src.name + suffix)
            if os.path.lexists(side):
                regular(side)
                copy_file(side, Path(str(scratch) + suffix))
        with closing(sqlite3.connect(scratch)) as db, closing(sqlite3.connect(dst)) as out:
            dst.chmod(0o600)
            db.backup(out)
            out.execute("PRAGMA journal_mode=DELETE")


def digest(path):
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
        return checksum.hexdigest()


def check_database(path, *, auth=False):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?immutable=1", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)],
                "Database integrity check failed")
        if auth:
            db.execute("SELECT 1 FROM sessions LIMIT 0")
        elif path.name.lower() == "paper.db":
            db.execute("SELECT key, value FROM settings LIMIT 0")


def unique_keys(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate manifest key")
    return obj


def verify(root):
    directory(root)
    require({item.name for item in root.iterdir()} <= {MANIFEST, "auth.db", "accounts", "validation.db", "journal.db"},
            "Unexpected backup entry")
    regular(root / MANIFEST)
    data = json.loads((root / MANIFEST).read_text(encoding="utf8"), object_pairs_hook=unique_keys)
    require(isinstance(data, dict) and data.get("version") == 1
            and isinstance(data.get("sha256"), dict), "Invalid manifest")
    # Derive paths exclusively from the filesystem, never from manifest input.
    files = {p.relative_to(root).as_posix(): p for p in payload(root)}
    require(set(files) == set(data["sha256"]), "Manifest file list mismatch")
    require({p for p in walk(root)} == set(files.values()) | {root / MANIFEST},
            "Unexpected backup file")
    for name, path in files.items():
        require(digest(path) == data["sha256"][name], "Checksum mismatch: " + name)
        if path.name.lower().endswith(DATABASES):
            check_database(path, auth=name == "auth.db")
    return files


def backup(source, target, *, forward=None, cache=None):
    directory(source)
    with destination(source, target):
        hashes = {}
        for path in payload(source):
            relative = path.relative_to(source)
            out = target / relative
            out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            if path.name.lower().endswith(DATABASES):
                snapshot(path, out)
            else:
                copy_file(path, out)
            hashes[relative.as_posix()] = digest(out)
        for folder, name in ((forward, "validation.db"), (cache, "journal.db")):
            if folder is not None and os.path.lexists(folder / name):
                directory(folder)
                regular(folder / name)
                require(name not in hashes, "Duplicate database source")
                snapshot(folder / name, target / name)
                hashes[name] = digest(target / name)
        with (target / MANIFEST).open("x", encoding="utf8") as stream:
            os.fchmod(stream.fileno(), 0o600)
            json.dump({"version": 1, "sha256": hashes}, stream, indent=2, sort_keys=True)
        verify(target)


def restore(source, target):
    files = verify(source)
    with destination(source, target):
        for name, path in files.items():
            out = target / name
            out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            copy_file(path, out)
            if name == "auth.db" or out.name.lower() == "paper.db":
                with closing(sqlite3.connect(out)) as db, db:
                    db.execute("PRAGMA trusted_schema=OFF")
                    if name == "auth.db":
                        db.execute("DELETE FROM sessions")
                        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                        if "setup" in tables:
                            db.execute("DELETE FROM setup")
                        if "enrollment" in tables:
                            db.execute("DELETE FROM enrollment")
                        if "invites" in tables:
                            db.execute("UPDATE invites SET revoked=1 WHERE used IS NULL")
                        require(not db.execute("SELECT 1 FROM sessions").fetchone(), "Sessions remain")
                    else:
                        db.execute("INSERT OR REPLACE INTO settings(key,value) VALUES('auto','false')")
                        require(db.execute("SELECT value FROM settings WHERE key='auto'").fetchall()
                                == [("false",)], "Cannot disable auto")
                check_database(out, auth=name == "auth.db")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in (backup, verify, restore):
        cmd = commands.add_parser(action.__name__)
        cmd.add_argument("source", type=Path)
        if action != verify:
            cmd.add_argument("destination", type=Path)
        if action == backup:
            cmd.add_argument("--forward", type=Path)
            cmd.add_argument("--cache", type=Path)
        cmd.set_defaults(action=action)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.action == verify:
            verify(args.source)
        elif args.action == backup:
            backup(args.source, args.destination, forward=args.forward, cache=args.cache)
        else:
            args.action(args.source, args.destination)
    except (OSError, ValueError, sqlite3.Error, RecursionError) as exc:
        parser.exit(1, f"{args.command} failed: {exc}\n")
    print(args.command, "OK")


if __name__ == "__main__":
    main()
