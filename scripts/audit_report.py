"""Read-only audit of the paper ledger and prediction chronology; never repair source history."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.performance import paper_report


def read_rows(path, table):
    with sqlite3.connect(f'file:{path}?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute(f'SELECT * FROM {table}')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paper', type=Path, default=ROOT / 'state/paper.db')
    p.add_argument('--journal', type=Path, default=ROOT / '.cache/journal.db')
    p.add_argument('--output', type=Path, default=ROOT / 'reports/audit/paper.json')
    a = p.parse_args()
    rows = read_rows(a.paper, 'trades')
    for r in rows:
        r['plan'] = json.loads(r['plan'] or '{}')
    report = paper_report(rows)
    predictions = read_rows(a.journal, 'predictions')
    from engine.journal import eligible_forecast
    import pandas as pd
    eligible = eligible_forecast(pd.DataFrame(predictions))
    report['journal'] = {'logged': len(predictions),
                         'after_nominal_target_open': sum(r['created'] >= r['target_ts'] for r in predictions),
                         'ineligible_chronology': int((~eligible).sum()),
                         'ineligible_scored': sum(not ok and r['hit'] is not None for ok, r in zip(eligible, predictions)),
                         'eligible_scored': sum(ok and r['hit'] is not None for ok, r in zip(eligible, predictions))}
    report['generated_at'] = datetime.now(timezone.utc).isoformat()
    report['created_range_utc'] = [datetime.fromtimestamp(fn(r['created'] for r in rows), timezone.utc).isoformat()
                                   for fn in (min, max)] if rows else []
    # Fingerprint the captured row content, including WAL-visible transactions.
    report['ledger_sha256'] = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    lines = ['# Paper ledger audit', '', f"Generated: {report['generated_at']}", '',
             '| Book | Closed | Win rate | Avg win | Avg loss | PF | Expectancy | Net P&L | Costs |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(v): return 'N/A' if v is None else f'{v:,.2f}'
    for book, m in report['books'].items():
        lines.append(f"| {book} | {m['n']} | {fmt(m['win_rate'] * 100 if m['n'] else None)}% | " +
                     ' | '.join(fmt(m[k]) for k in ('average_win','average_loss','profit_factor','expectancy','pnl','cost')) + ' |')
    lines += ['', '## Breakdown (net dollars)', '', '| Book | Dimension | Value | Closed | P&L | Costs |', '|---|---|---|---:|---:|---:|']
    for m in report['groups']:
        lines.append(f"| {m['book']} | {m['dimension']} | {m['value']} | {m['n']} | {fmt(m['pnl'])} | {fmt(m['cost'])} |")
    lines += ['', '## Interpretation', ''] + ['- ' + s for s in report['limitations']]
    lines += ['', 'Sharpe is unavailable without portfolio equity marks. Unknown is not zero.', '',
              'Journal chronology: `' + json.dumps(report['journal']) + '`',
              'Nominal target timestamps label bar opens. Eligibility also checks actual close/availability and entry-data staleness.', '']
    a.output.with_suffix('.md').write_text('\n'.join(lines))
    print(json.dumps({'books': report['books'], 'journal': report['journal']}, indent=2))


if __name__ == '__main__': main()
