"""Exercise restore and forced process recovery in an offline, temporary local Linux container."""
import hashlib
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CHECK = """
import hashlib, os, pathlib, subprocess, sys, time
from scripts import forward_handoff as transfer
from engine.forward_worker import health
os.umask(0o077)
root = pathlib.Path('/tmp/drill')
root.mkdir()
path = pathlib.Path('/tmp/stage.db')
path.write_bytes(sys.stdin.buffer.read())
digest = sys.argv[1]
expected = transfer.verify(path, digest)
assert transfer.restore(path, digest) == expected
command = [sys.executable,'scripts/collect_forward.py']
last = 0
for attempt in range(2):
    worker = subprocess.Popen(command+['--watch'])
    try:
        for _ in range(100):
            report = health()
            if report.get('checked',0)>last and report['healthy']:
                break
            if worker.poll() is not None:
                raise RuntimeError('worker exited')
            time.sleep(.1)
        else:
            raise RuntimeError('Missing fresh heartbeat')
        assert set(report['symbols']) == {'BTC','ETH'}
        if attempt:
            assert report['symbols']==original
        original = report['symbols']
        last = report['checked']
        duplicate = subprocess.run(command,capture_output=True,timeout=10)
        assert duplicate.returncode and b"Another forward collector is active" in duplicate.stderr, duplicate.stderr
    finally:
        worker.kill()
        worker.wait(timeout=5)
    assert transfer.verify(root/'validation.db',digest)==expected
print('Verified two starts, lock refusal, heartbeat recovery and unchanged snapshot',expected)
"""


def drill(image="quant-pilot:selection"):
    # Read a consistent private copy. Never lock, stop or start the installed job.
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        source = ROOT/'state/validation.db'
        with closing(sqlite3.connect(source.as_uri()+'?mode=ro',uri=True)) as db:
            with closing(sqlite3.connect(work/'validation.db')) as target:
                db.backup(target)
        snapshot = work/'out/ledger.db'
        snapshot.parent.mkdir()
        subprocess.run([sys.executable,'scripts/forward_handoff.py','export',str(snapshot)],
                       env=dict(os.environ,QUANT_FORWARD_DIR=directory),cwd=ROOT,check=True)
        raw = snapshot.read_bytes()
        subprocess.run(['docker','--context','colima-quant-pilot','run','--rm','-i','--pull=never',
                        '--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges',
                        '--tmpfs','/tmp:rw,nosuid,nodev,size=128m','-e','QUANT_FORWARD_DIR=/tmp/drill',
                        image,'python','-c',CHECK,hashlib.sha256(raw).hexdigest()],
                       input=raw,timeout=75,check=True)


if __name__=='__main__':
    drill()
