import unittest

import numpy as np
import pandas as pd
from engine.strategy_selection import FIELDS, path_r, support, supported
from scripts.selection_trial import evaluate, compare


class StrategySelection(unittest.TestCase):
    def test_gap_and_conflicts_both_sides(self):
        for direction in [1,-1]:
            data = np.array([[[100,122,88,104],[100,101,99,100]],
                             [[100,104,95,101],[85,130,81,90]],
                             [[100,104,95,101],[121,130,80,90]],
                             [[100,104,95,101],[102,107,95,105]]],float)
            if direction==-1:
                data = 200-data[:,:,[0,2,1,3]]
            np.testing.assert_allclose(path_r(data,.1,.2,direction),[-1,-1.5,2,.5])

    def test_windows_and_costs(self):
        df = pd.DataFrame([[100,110,100,107]]*192,columns=FIELDS)
        profile = support(df,100,90,120,1,12)
        self.assertTrue(supported(profile,.1))
        self.assertFalse(supported(profile,profile['older_gross_r']))
        self.assertFalse(supported(profile,float('nan')))
        self.assertFalse(supported(dict(profile,recent_gross_r=-.1),0))
        with self.assertRaises(ValueError):
            support(df.iloc[:-1],100,90,120,1,12)
        for bad in (np.nan,90):
            df.iloc[10,1] = bad
            with self.assertRaises(ValueError):
                support(df,100,90,120,1,12)

    def test_future_does_not_change_selection(self):
        df = pd.DataFrame([[100,101,99,100]]*1013,columns=FIELDS,
                          index=pd.date_range('2025-01-01',periods=1013,freq='4h',tz='UTC'))
        first = evaluate('SOL',df)[0]
        df.iloc[1001:] = [100,130,99,120]
        second = evaluate('SOL',df)[0]
        self.assertNotEqual(first['net'],second['net'])
        for key in ('base','keep','side'):
            self.assertEqual(first[key],second[key])

    def test_no_promotion_or_division_by_zero(self):
        result = compare([dict(base=False,keep=True,net=1,doubled=.9)])
        self.assertEqual(result['candidate']['trades'],0)
        self.assertIsNone(result['candidate']['win_rate'])
