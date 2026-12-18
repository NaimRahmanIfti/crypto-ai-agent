"""Read-only check of paired probabilities recorded by the desk after the audit."""
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import journal
from engine.calibration_audit import reliability


def summarize(df):
    eligible = journal.eligible_forecast(df)
    paired = []
    pending = 0
    for row in df[eligible].itertuples():
        try:
            info = json.loads(row.factors or '{}')
            if (not isinstance(info, dict) or info.get('calibration_version') != 1
                    or row.target_ts - row.bar_ts != 14400):
                continue
            scores = [float(info['raw']), float(row.p_up), float(info['prior'])]
            if not all(0 <= p <= 1 for p in scores):
                continue
            if not row.resolved:
                pending += 1
            elif np.isfinite(float(row.ret)):
                paired.append([*scores, float(row.ret) > 0])
        except (KeyError, TypeError, ValueError):
            continue
    report = dict(seen=len(df), scored=len(paired), pending=pending,
                  excluded=len(df)-len(paired)-pending, promotion_allowed=False)
    if paired:
        raw, calibrated, prior, y = np.array(paired).T
        report.update(raw=reliability(raw, y), calibrated=reliability(calibrated, y),
                      brier_prior=float(np.mean((prior-y)**2)))
    return report


if __name__ == '__main__':
    path = Path(journal.DB_PATH).resolve()
    with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as db:
        df = pd.read_sql_query("""SELECT * FROM predictions WHERE kind='ml' AND asset='crypto'
                               AND interval='4h' AND res_interval='4h'""", db)
    print(json.dumps({s: summarize(df[df.symbol == s]) for s in ('BTC','ETH')},
                     indent=2, allow_nan=False))
