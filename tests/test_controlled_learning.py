import json

import pandas as pd
import pytest

from engine import controlled_learning as learning, data, journal


def factors():
    return dict(trend=-1., momentum=.8, pattern=0., structure=0., volume=0., meanrev=0.)


def series():
    return [dict(start=i*11, end=i*11+10, known=i*11+10, factors=factors(), ret=.01)
            for i in range(300)]


def test_candidate_is_frozen_before_reversal():
    rows = series()
    result = learning.review(rows)
    assert result['changes'] == {'trend': .9}
    assert result['status'] == 'research_only'
    assert not result['promotion_allowed']
    for row in rows[200:]:
        row['ret'] = -.01
    failed = learning.review(rows)
    assert failed['fingerprint'] == result['fingerprint']
    assert failed['status'] == 'rejected'
    assert not failed['promotion_allowed']
    assert journal.learned_weights('crypto') == {}


def test_duplicate_overlap_and_late_resolution():
    rows = series()
    assert learning.review(rows[:199]*2)['status'] == 'collecting'
    rows[1]['known'] = rows[201]['start']
    rows.append(dict(rows[0], start=2, end=12, known=12))
    report = learning.review(rows)
    assert report['test_n'] == 98 and report['status'] == 'awaiting_test'
    assert 'candidate' not in report


def test_conflicting_training_halves():
    rows = series()
    for row in rows[100:200]:
        row['ret'] = -.01
    assert learning.review(rows)['status'] == 'no_candidate'


@pytest.mark.parametrize('offset,bad_payload', [(301,False),(-1,False),(0,True)])
def test_bad_record_excluded(offset, bad_payload):
    f = factors()
    payload = 'broken' if bad_payload else json.dumps(f)
    assert learning.observation(14400+offset, 0, 144000, 160000, payload,
                                learning.blend(f,{}), .01) is None


def test_journal_resolution_is_scoped_and_durable(tmp_path, monkeypatch):
    monkeypatch.setattr(data, 'CACHE_DIR', str(tmp_path))
    monkeypatch.setattr(data, 'DEMO', False)
    monkeypatch.setattr(journal, '_conn', None)
    now = [14400]
    monkeypatch.setattr(journal.time, 'time', lambda: now[0])
    f = factors()
    for symbol in ['BTC', 'ETH']:
        journal.log(symbol,'crypto','4h','desk_swing',0,144000,100,
                    score=learning.blend(f,{}), factors=f)
    now[0] = 180000
    for symbol, timestamp in [('BTC',144000), ('ETH',158400)]:
        closes = pd.Series([100.,101.],index=pd.to_datetime([0,timestamp],unit='s',utc=True))
        journal.resolve_with(symbol,'crypto','4h',closes)
        journal.resolve_with(symbol,'crypto','4h',closes)
    journal.regrade()
    journal._db().close()
    journal._conn = None
    assert journal.swing_review('BTC','crypto','4h')['train_n'] == 1
    assert journal.swing_review('ETH','crypto','4h')['train_n'] == 0
    assert journal.swing_review('BTC','stock','4h') is None
    assert journal.swing_review('BTC','crypto','1d') is None
    assert journal.track_record('crypto','ETH')['resolved'] == 0
    journal._db().close()
