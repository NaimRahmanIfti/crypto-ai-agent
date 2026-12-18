"""Forecast reliability diagnostics only. No position or execution logic."""
import numpy as np
from sklearn.linear_model import LogisticRegression


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def reliability(p, y):
    p, y = np.asarray(p, dtype=float), np.asarray(y)
    if (p.ndim != 1 or not len(p) or p.shape != y.shape
            or not ((p >= 0) & (p <= 1)).all() or not np.isin(y, [0, 1]).all()):
        raise ValueError("Expected aligned probabilities and binary outcomes")
    confidence = np.maximum(p, 1 - p)
    correct = (p > .5) == y

    def summarize(mask):
        n = int(mask.sum())
        result = dict(n=n, coverage=n / len(p), accuracy=None, confidence=None, gap=None)
        if n:
            acc = float(correct[mask].mean())
            mean = float(confidence[mask].mean())
            result.update(accuracy=acc, confidence=mean, gap=mean - acc)
        return result

    bins = np.searchsorted([.55, .60, .70], confidence, side='right')
    return dict(n=len(p), brier=float(np.mean((p - y) ** 2)),
                bands={label: summarize(bins == i) for i, label in enumerate(
                    ['50-55', '55-60', '60-70', '70-100'])},
                thresholds={str(t): summarize((confidence >= t / 100) & (p != .5))
                            for t in (50, 55, 60)})


def audit(p, y, split, horizon=1):
    """Freeze the probability transformation before the test window."""
    p, y = np.asarray(p, dtype=float), np.asarray(y)
    end = split - horizon
    if horizon < 1 or end < 1 or split >= len(p) or p.shape != y.shape:
        raise ValueError("Invalid calibration split")
    if not ((p >= 0) & (p <= 1)).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid probability or target")
    x = logit(p).reshape(-1, 1)
    fit = LogisticRegression(C=1.0).fit(x[:end], y[:end])
    calibrated = fit.predict_proba(x[split:])[:, 1]
    prior = float(y[:end].mean())
    test = y[split:]
    return dict(train_n=end, test_n=len(test), purge=horizon, prior=prior,
                brier_prior=float(np.mean((test - prior) ** 2)),
                raw=reliability(p[split:], test), calibrated=reliability(calibrated, test))
