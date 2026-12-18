"""One frozen swing-weight experiment per asset, symbol and interval. No orders."""
import hashlib
import json

import numpy as np

from .analyst import SWING_WEIGHTS

TRAIN = 200
TEST = 100
# Technical inputs only. Keep risk penalties and contextual inputs unchanged.
TUNABLE = ('trend', 'momentum', 'structure', 'volume', 'pattern', 'meanrev')


def blend(factors, changes):
    weights = {k: w * changes.get(k, 1.) for k, w in SWING_WEIGHTS.items() if k in factors}
    return sum(factors[k] * w for k, w in weights.items()) / sum(weights.values())


def _predictions(rows, changes):
    scores = np.array([blend(r['factors'], changes) for r in rows])
    actual = np.sign([r['ret'] for r in rows])
    calls = np.where(scores > .12, 1, np.where(scores <= -.12, -1, 0))
    return scores, actual, calls


def _metrics(rows, changes):
    scores, actual, calls = _predictions(rows, changes)
    active = calls != 0
    return dict(loss=float(np.mean((scores - actual)**2)), calls=int(active.sum()),
                correct=int(((calls == actual) & active).sum()),
                accuracy=float((calls[active] == actual[active]).mean()) if active.any() else None)


def _proposal(rows):
    halves = (rows[:TRAIN//2], rows[TRAIN//2:])
    scores = {}
    for key in TUNABLE:
        gains = []
        for half in halves:
            if sum(abs(r['factors'].get(key, 0)) > .15 for r in half) < 40:
                break
            gains.append(_metrics(half, {})['loss'] - _metrics(half, {key: .9})['loss'])
        if len(gains) == 2 and min(gains) > 0:
            scores[key] = min(gains)
    return {k: .9 for k in sorted(scores, key=scores.get, reverse=True)[:2]}


def review(rows):
    """Replay one chronological series. Training labels must be available before testing."""
    kept = []
    for row in sorted(rows, key=lambda x: x['start']):
        if kept and row['start'] <= kept[-1]['end']:
            continue
        if row['start'] >= row['end'] or row['known'] < row['end']:
            raise ValueError('Invalid outcome timestamps')
        if len(kept) >= TRAIN and row['start'] <= cutoff:
            continue
        kept.append(row)
        if len(kept) == TRAIN:
            cutoff = max(r['known'] for r in kept)
        if len(kept) == TRAIN + TEST:
            break
    result = dict(status='collecting', train_n=min(len(kept), TRAIN), train_required=TRAIN,
                  test_n=max(0, len(kept)-TRAIN), test_required=TEST, changes={},
                  promotion_allowed=False)
    if len(kept) < TRAIN:
        return result
    train = kept[:TRAIN]
    changes = _proposal(train)
    spec = dict(version=1, baseline=SWING_WEIGHTS, changes=changes, train=train)
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()
    result.update(changes=changes, fingerprint=digest, cutoff=cutoff, status='awaiting_test')
    if not changes:
        result.update(status='no_candidate', test_n=0)
    elif len(kept) == TRAIN + TEST:
        test = kept[TRAIN:]
        base, candidate = _metrics(test, {}), _metrics(test, changes)
        _, actual, original = _predictions(test, {})
        _, _, proposed = _predictions(test, changes)
        result['paired'] = dict(
            skipped_correct=int(((original == actual) & (original != 0) & (proposed == 0)).sum()),
            skipped_wrong=int(((original != actual) & (original != 0) & (proposed == 0)).sum()),
            added=int(((original == 0) & (proposed != 0)).sum()),
            reversed=int(((original * proposed) < 0).sum()))
        result.update(status='research_only' if candidate['loss'] < base['loss'] else 'rejected',
                      baseline=base, candidate=candidate)
    return result


def observation(created, opened, target, known, payload, score, ret):
    """Accept only timely ten-bar crypto 4h decisions matching the fixed desk blend."""
    start, end = opened + 14400, target + 14400
    if (target - opened != 10 * 14400 or not start <= created <= start + 300
            or known < end or not np.isfinite(ret)):
        return None
    try:
        factors = json.loads(payload)
        if not isinstance(factors, dict) or not set(TUNABLE).issubset(factors):
            return None
        if not all(type(v) in (int, float) and -1 <= v <= 1 for v in factors.values()):
            return None
        if not np.isclose(blend(factors, {}), score, atol=1e-10, rtol=0):
            return None
    except (ValueError, TypeError, OverflowError):
        return None
    return dict(start=start, end=end, known=known, factors=factors, ret=ret)
