import json

import numpy as np
import pandas as pd
import pytest

from engine import data, journal
from engine.calibration_audit import audit, reliability
from engine.model import calibrate
from scripts.calibration_forward import summarize


def test_filters_include_both_directions_and_skip_ties():
    table = reliability([.5, .45, .55, .58], [1, 0, 1, 0])['thresholds']
    assert table['50']['n'] == 3
    assert table['55']['accuracy'] == pytest.approx(2/3)
    assert table['60']['n'] == 0 and table['60']['accuracy'] is None


def test_purge_and_holdout_dont_affect_fit():
    p = np.linspace(.1, .9, 100)
    y = np.arange(100) % 2
    original = audit(p, y, 70, 3)
    y[67:70] = 1-y[67:70]
    assert original == audit(p, y, 70, 3)
    y[70:] = 1-y[70:]
    repeat = audit(p, y, 70, 3)
    assert original['calibrated']['thresholds']['50']['confidence'] == repeat['calibrated']['thresholds']['50']['confidence']
    assert original['calibrated']['brier'] != repeat['calibrated']['brier']


def test_insufficient_aligned_outcomes():
    _, meta = calibrate(pd.Series([.5]*500), pd.Series([1,-1]*130), .6)
    assert not meta['applied']


@pytest.mark.parametrize('missing', [False, True])
def test_forward_excludes_late_and_missing(tmp_path, monkeypatch, missing):
    monkeypatch.setattr(data, 'CACHE_DIR', str(tmp_path))
    monkeypatch.setattr(data, 'DEMO', False)
    monkeypatch.setattr(journal, '_conn', None)
    now = [14400]
    monkeypatch.setattr(journal.time, 'time', lambda: now[0])
    journal.log('BTC','crypto','4h','ml',0,14400,100,p_up=.55,
                factors=dict(calibration_version=1,raw=.70,prior=.5))
    idx = pd.to_datetime([0,28800 if missing else 14400],unit='s',utc=True)
    closes = pd.Series([100,101],index=idx)
    journal.resolve_with('BTC','crypto','4h',closes)
    assert summarize(journal._frame())['pending'] == 1
    now[0] = 43200
    journal.resolve_with('BTC','crypto','4h',closes)
    df = journal._frame()
    result = summarize(df)
    assert result['scored'] == int(not missing)
    if not missing:
        assert result['raw']['brier'] == pytest.approx(.09)
        assert result['calibrated']['brier'] == pytest.approx(.2025)
    df['created'] = 14701
    assert summarize(df)['excluded'] == 1
    json.dumps(result, allow_nan=False)
    journal._db().close()
