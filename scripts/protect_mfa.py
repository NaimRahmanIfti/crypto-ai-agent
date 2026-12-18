"""Offline operation on a stopped installation. Never prints the seed or key."""
import argparse
import os
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import privacy


def seal(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError("Select a regular existing authentication database")
    privacy.authenticator_key()
    db = sqlite3.connect(path, timeout=2)
    try:
        db.execute("PRAGMA secure_delete=ON")
        db.execute("BEGIN EXCLUSIVE")
        changed = 0
        for uid, stored in db.execute("SELECT id,totp FROM users WHERE totp IS NOT NULL").fetchall():
            if stored.startswith('enc1:'):
                privacy.read_seed(uid, stored)
                continue
            value = privacy.protect_seed(uid, stored)
            if privacy.read_seed(uid, value) != stored:
                raise ValueError("Seed verification failed")
            db.execute("UPDATE users SET totp=? WHERE id=?", (value,uid))
            changed += 1
        if changed:
            db.execute("DELETE FROM sessions")
        db.commit()
        return changed
    finally:
        db.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    op = parser.add_mutually_exclusive_group(required=True)
    op.add_argument('--create-key', type=Path)
    op.add_argument('--seal', type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.create_key:
        from cryptography.fernet import Fernet
        with args.create_key.open('xb') as out:
            out.write(Fernet.generate_key())
        print('Key created. Keep a separate protected recovery copy.')
    else:
        print('Authenticator records sealed:', seal(args.seal))
