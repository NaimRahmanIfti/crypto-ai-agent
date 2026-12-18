import json

import numpy as np
import pandas as pd
import pytest

from engine.challenge import compare


def fixture(n):
    frame = pd.DataFrame({'open': 100., 'close': 100.},
                         index=pd.date_range('2025-01-01', periods=n*11+1, freq='4h', tz='UTC'))
    # Baseline .125, then .106 after reducing the trend weight.
    rows = [dict(start=i, end=i+10, factors=dict(trend=.45, momentum=-.28125))
            for i in range(0, n*11, 11)]
    return frame, rows


def test_delay_exit_and_fees_mark_to_market():
    frame, rows = fixture(1)
    frame.iloc[1] = [200, 160]
    frame.iloc[2] = [100, 80]
    frame.iloc[11] = [120, 60]
    result = compare(frame, rows, {'trend': .9})
    assert result['changed_entries'] == 1
    assert result['promotion_allowed'] is False
    for case, fee in [('gross', 0), ('normal', .0015), ('stress', .003)]:
        stats = result[case]['champion']
        assert stats['net'] == pytest.approx(1.2*(1-fee)**2-1)
        assert stats['max_drawdown'] == pytest.approx(.8*(1-fee)-1)
        assert stats['exposed_bars'] == 9
        assert result[case]['challenger']['net'] == 0
        assert result[case]['challenger']['sharpe'] is None
        assert result[case]['paired']['net_delta'] == pytest.approx(-stats['net'])
    json.dumps(result, allow_nan=False)


def test_identical_paths_and_matched_bootstrap():
    df, rows = fixture(12)
    same = compare(df, rows, {})['normal']
    assert same['paired']['interval95'] is None
    assert same['champion'] == same['challenger']
    assert same['champion']['net'] == pytest.approx(.9985**24-1)
    result = compare(df, rows, {'trend': .9})['normal']
    assert result['paired']['interval95'] == pytest.approx([1-.9985**24]*2)


@pytest.mark.parametrize('failure', ['gap', 'overlap', 'missing_exit', 'invalid'])
def test_reject_unmatched_data(failure):
    df, rows = fixture(2)
    if failure == 'gap':
        rows[1]['start'] += 1
    if failure == 'overlap':
        rows[0]['end'] += 1
    if failure == 'missing_exit':
        df = df.iloc[:-1]
    if failure == 'invalid':
        df.iloc[4, 1] = np.nan
    with pytest.raises(ValueError):
        compare(df, rows, {})
