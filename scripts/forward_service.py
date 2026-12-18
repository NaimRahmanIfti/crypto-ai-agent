"""Manage the current user's macOS forward research collector."""
import argparse
import os
from pathlib import Path
import plistlib
import subprocess
import sys

LABEL = 'local.quant-terminal.forward'
ROOT = Path(__file__).resolve().parents[1]
PLIST = Path.home() / 'Library' / 'LaunchAgents' / (LABEL + '.plist')


def definition():
    return dict(Label=LABEL, ProgramArguments=[str(ROOT/'.venv/bin/python'),
                str(ROOT/'scripts/collect_forward.py')], WorkingDirectory=str(ROOT),
                RunAtLoad=True, StartInterval=30, ProcessType='Background',
                EnvironmentVariables=dict(QUANT_DEMO='0', QUANT_PAPER_AUTOSTART='0',
                                          QUANT_STATE_DIR=str(ROOT/'state')))


def main(action):
    if sys.platform != 'darwin':
        raise SystemExit('This service requires macOS.')
    domain = f'gui/{os.getuid()}'
    job = domain + '/' + LABEL
    spec = definition()
    if action == 'status':
        return subprocess.call(['launchctl', 'print', job])
    if PLIST.exists() and plistlib.loads(PLIST.read_bytes()) != spec:
        raise SystemExit('Another service owns this file. No changes made.')
    loaded = subprocess.run(['launchctl','print',job], capture_output=True).returncode == 0
    if loaded and not PLIST.exists():
        raise SystemExit('Existing registration has no matching plist.')
    if action == 'remove':
        if loaded:
            subprocess.run(['launchctl', 'bootout', job], check=True)
        PLIST.unlink(missing_ok=True)
        return 0
    subprocess.run([*spec['ProgramArguments'], '--check'], cwd=ROOT, check=True,
                   env={**os.environ, **spec['EnvironmentVariables']})
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    if not PLIST.exists():
        with PLIST.open('xb') as handle:
            plistlib.dump(spec, handle)
    if not loaded:
        subprocess.run(['launchctl','bootstrap',domain,str(PLIST)],check=True)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['install','remove','status'])
    sys.exit(main(parser.parse_args().action))
