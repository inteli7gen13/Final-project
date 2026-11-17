import unittest
import tempfile
from pathlib import Path
from itertools import product
from unittest.mock import patch
import numpy as np
import pandas as pd
from data_loader import stocks
from sharpe_search import coarse_grid, fine_grid, hold, scores, select_portfolio, final_test
from historical_risk import load_daily_returns


class SharpeSearchTests(unittest.TestCase):
    def test_excel_day_month_dates_are_not_swapped(self):
        table = pd.DataFrame({'Date':['10/11/2025','11/11/2025'],
                              **{s+'_Return':[.01,.02] for s in stocks}})
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'returns.csv'
            table.to_csv(path,index=False)
            loaded=load_daily_returns(path)
        self.assertEqual(loaded.index[0],pd.Timestamp('2025-11-10'))

    def test_grid_contains_every_remainder_position_and_no_duplicates(self):
        grid = coarse_grid()
        actual = set(map(tuple, grid))
        expected = set()
        for w in product(range(5,36), repeat=3):
            row = (*w, 100-sum(w))
            if 5 <= row[-1] <= 35 and sum(x in range(5,36,3) for x in row) >= 3:
                expected.add(row)
        self.assertEqual(actual, expected)
        self.assertEqual(len(actual), len(grid))
        self.assertTrue((grid.sum(axis=1)==100).all())

    def test_fine_grid_respects_center_bounds_and_total(self):
        center = np.array([5,25,35,35])
        grid = fine_grid(center)
        self.assertTrue((np.abs(grid-center)<=2).all())
        self.assertTrue(((grid>=5)&(grid<=35)).all())
        self.assertTrue((grid.sum(axis=1)==100).all())

    def test_buy_hold_hand_calculation(self):
        frame = pd.DataFrame([[1.,0.],[-.5,0.]])
        daily, value = hold(frame,[.5,.5])
        np.testing.assert_allclose(value[:,0],[1.5,1.])
        np.testing.assert_allclose(daily[:,0],[.5,-1/3])
        self.assertTrue(np.isnan(scores(np.zeros((5,1)))[0]))

    def test_no_validation_survivor(self):
        frame = pd.DataFrame(0.,index=pd.bdate_range('2025-01-01',periods=12),columns=stocks)
        _,fine,selected,_ = select_portfolio(frame.iloc[:8],frame.iloc[8:])
        self.assertIsNone(selected)
        self.assertTrue(fine.empty)

    def test_selection_uses_validation_and_train_only_and_final_days_match(self):
        rng=np.random.default_rng(45)
        frame=pd.DataFrame(rng.normal(.001,.015,(40,6)),columns=stocks,
                           index=pd.bdate_range('2025-01-01',periods=40))
        coarse,fine,selected,counts=select_portfolio(frame.iloc[:20],frame.iloc[20:28])
        self.assertIsNotNone(selected)
        self.assertGreaterEqual(selected['Validation_Sharpe'],selected['Benchmark_Validation_Sharpe'])
        self.assertAlmostEqual(sum(selected[s] for s in stocks),100)
        with patch('sharpe_search.select_portfolio',side_effect=AssertionError('No reselection')):
            summary,daily=final_test(frame.iloc[28:],selected,100)
            changed=frame.iloc[28:]*-1
            other,_=final_test(changed,selected,100)
        self.assertFalse(summary.equals(other))
        parts=[f.Date.tolist() for _,f in daily.groupby('Portfolio')]
        self.assertEqual(parts[0],parts[1])
        self.assertEqual(parts[0],frame.index[28:].tolist())
        self.assertEqual(summary.Days.tolist(),[12,12])


if __name__=='__main__':
    unittest.main()
