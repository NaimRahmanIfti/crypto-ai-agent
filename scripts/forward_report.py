#!/usr/bin/env python3
"""Report the isolated immutable forward ledger; never import old journal results."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit full machine-readable report")
    parser.add_argument("--demo", action="store_true", help="read the isolated synthetic demo ledger")
    parser.add_argument("--bootstrap", type=int, default=2000, help="bootstrap repetitions (minimum 200)")
    args = parser.parse_args()
    if args.bootstrap < 200:
        parser.error("--bootstrap must be at least 200")
    from engine import data
    from engine.validation import forward_report
    data.DEMO = args.demo
    result = forward_report(repetitions=args.bootstrap)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    print("Forward validation — " + ("SYNTHETIC DEMO" if args.demo else "paper research"))
    print(f"Ledger: {result['storage']}\nRegistered trials: {result['trials']}")
    for s in result["strategies"]:
        p = s["spec"]
        print(f"\n{p['name']} [{s['strategy_id'][:12]}] {s['role']} / {p['asset']} / {p['horizon']} / {p['timeframe']}")
        print(f"Decisions {s['decisions']}; resolved trades {s['resolved_trades']}; NO TRADE {s['no_trade']}; pending {s['pending']} ({s['overdue']} overdue); excluded {s['excluded']}, missed windows {s['missed_windows']}")
        print(f"Trade days {s['trade_days']}; regimes {s['regimes']}; {s['evidence_status']}")
        print("Net return uncertainty: " + json.dumps(s["uncertainty"]))
    for c in result["comparisons"]:
        print(f"\nChallenger {c['challenger_id'][:12]} minus champion {c['champion_id'][:12]}: {c['paired']} identical-observation pairs; {c['unpaired_challenger']} unpaired challenger outcomes")
        print(json.dumps(c["delta_uncertainty"]))
    for note in result["limitations"]:
        print("- " + note)


if __name__ == "__main__":
    main()
