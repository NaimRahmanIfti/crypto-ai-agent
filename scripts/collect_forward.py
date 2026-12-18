"""Collect real research observations. No portfolio writes or orders."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.forward_collector import register
from engine.forward_worker import cycle, exclusive, health, preflight

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--register', action='store_true')
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--health', action='store_true', help='exit nonzero on missing, stale or failed worker')
    parser.add_argument('--check', action='store_true', help='check local trial fingerprints without collecting')
    args = parser.parse_args()
    if args.health:
        report = health()
        print(json.dumps(report))
        sys.exit(0 if report['healthy'] else 1)
    if args.check:
        preflight()
        print('Ready: registered BTC and ETH trials match the local model.')
        sys.exit(0)
    with exclusive():
        if args.register:
            register()
        previous = None
        while True:
            results = cycle()
            if results != previous:
                print(json.dumps(results), flush=True)
                previous = results
            if not args.watch:
                sys.exit(int(any('error' in r for r in results)))
            time.sleep(30)
