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
from sharpe_search import lock_portfolios, final_test_many, sharpe_stability


class SharpeSearchTests(unittest.TestCase):
    def test_lock_top_three_distinct_stock_groups(self):
        records = []
        for i, value in enumerate([.1, .4, .3, .2]):
            records.append({'Group': '+'.join(stocks[:4]), **dict.fromkeys(stocks, 0),
                stocks[0]: 20+i, stocks[1]: 30-i, stocks[2]: 25, stocks[3]: 25,
                'Validation_Sharpe': value, 'Passed': True})
        # The first group has several high-scoring allocations but gets only one slot.
        for group, value in [(stocks[1:5], .25), (stocks[2:6], .15), (stocks[0:3]+stocks[5:], .05)]:
            records.append({'Group': '+'.join(group), **dict.fromkeys(stocks, 0),
                            **dict.fromkeys(group, 25), 'Validation_Sharpe': value, 'Passed': True})
        frame = pd.DataFrame(records + [records[1], dict(records[0], Passed=False, Validation_Sharpe=9)])
        locked = lock_portfolios(frame)
        self.assertEqual([r['Validation_Rank'] for r in locked], [1,2,3])
        self.assertEqual([r['Validation_Sharpe'] for r in locked], [.4,.25,.15])
        self.assertEqual(len({r['Group'] for r in locked}), 3)
        self.assertEqual(locked[0][stocks[0]], 21)
        self.assertEqual(len(lock_portfolios(frame.iloc[:2])), 1)
        self.assertEqual(lock_portfolios(frame.iloc[:0]), [])
        test = pd.DataFrame(np.random.default_rng(55).normal(.001,.01,(8,6)),
                            columns=stocks, index=pd.bdate_range('2025-01-01',periods=8))
        before = [dict(r) for r in locked]
        with patch('sharpe_search.lock_portfolios', side_effect=AssertionError('No reselection')):
            summary, daily = final_test_many(test, locked, 100)
        self.assertEqual(locked, before)
        self.assertEqual(len(summary), 6)
        self.assertEqual(len(daily), 48)
        for _, pair in daily.groupby('Validation_Rank'):
            for _, path in pair.groupby('Portfolio'):
                self.assertEqual(path.Date.tolist(), test.index.tolist())
        self.assertEqual(summary.Validation_Rank.tolist(), [1,1,2,2,3,3])

    def test_sharpe_stability_is_report_only_and_uses_gap_limit(self):
        locked = [{'Validation_Rank': 1, 'Validation_Sharpe': .20},
                  {'Validation_Rank': 2, 'Validation_Sharpe': .10}]
        summary = pd.DataFrame({'Validation_Rank': [1, 1, 2, 2],
            'Portfolio': ['Selected', 'Equal_4'] * 2, 'Days': 76,
            'Daily_Sharpe': [-.50, .0, .12, .0]})
        before = [dict(r) for r in locked]
        out = sharpe_stability(summary, locked, 50)
        self.assertEqual(locked, before)
        self.assertEqual(len(out), len(summary))
        sel = out[out.Portfolio.eq('Selected')]
        limit = 2 * np.sqrt((1 + .5 * .2**2) / 50 + (1 + .5 * .5**2) / 76)
        self.assertAlmostEqual(sel.Sharpe_Gap_Limit.iloc[0], limit)
        self.assertAlmostEqual(sel.Sharpe_Gap.iloc[0], -.70)
        self.assertEqual(sel.Sharpe_Stable.tolist(), [False, True])
        self.assertTrue(out[out.Portfolio.eq('Equal_4')].Sharpe_Stable.isna().all())
        fixed = sharpe_stability(summary, locked, 50, max_gap=.01)
        self.assertEqual(fixed[fixed.Portfolio.eq('Selected')].Sharpe_Stable.tolist(), [False, False])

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
        # log return ของ +100% แล้ว -50% (หุ้นแรก) และ 0% (หุ้นที่สอง)
        frame = pd.DataFrame(np.log([[2.,1.],[.5,1.]]))
        daily, value = hold(frame,[.5,.5])
        np.testing.assert_allclose(value[:,0],[1.5,1.])
        np.testing.assert_allclose(daily[:,0],[np.log(1.5),np.log(1/1.5)])
        # log return ของพอร์ตบวกข้ามวันได้: ผลรวม = ln(มูลค่าสุดท้าย)
        self.assertAlmostEqual(daily[:,0].sum(), np.log(value[-1,0]), places=14)
        self.assertTrue(np.isnan(scores(np.zeros((5,1)))[0]))

    def test_buy_hold_wealth_is_weighted_sum_of_exp_cumsum(self):
        rng = np.random.default_rng(3)
        frame = pd.DataFrame(rng.normal(0, .02, (6, 4)))
        weights = np.array([.1, .2, .3, .4])
        daily, value = hold(frame, weights)
        expected = np.exp(frame.cumsum().to_numpy()) @ weights
        np.testing.assert_allclose(value[:, 0], expected)
        np.testing.assert_allclose(daily[:, 0], np.diff(np.log(np.r_[1, expected])))

    def test_no_validation_survivor(self):
        frame = pd.DataFrame(0.,index=pd.bdate_range('2025-01-01',periods=12),columns=stocks)
        _,fine,selected,_ = select_portfolio(frame.iloc[:8],frame.iloc[8:])
        self.assertIsNone(selected)
        self.assertTrue(fine.empty)

    def test_top_five_per_group_and_unique_refinement(self):
        rng = np.random.default_rng(45)
        frame = pd.DataFrame(rng.normal(.001, .015, (40, 6)), columns=stocks,
                             index=pd.bdate_range('2025-01-01', periods=40))
        train, validation = frame.iloc[:20], frame.iloc[20:28]
        coarse, fine, _, counts = select_portfolio(train, validation)
        self.assertEqual(len(coarse), 75)
        self.assertEqual(counts['validation_candidates'], 75)
        self.assertEqual(counts['coarse_candidates'], 30600)
        for group, rows in coarse.groupby('Group', sort=False):
            self.assertEqual(rows.Train_Rank.tolist(), [1, 2, 3, 4, 5])
            self.assertTrue(rows.Train_Sharpe.is_monotonic_decreasing)
            daily, _ = hold(train[group.split('+')], coarse_grid()/100)
            np.testing.assert_allclose(rows.Train_Sharpe, np.sort(scores(daily))[-5:][::-1])
        self.assertFalse(fine.duplicated(['Group'] + stocks).any())
        self.assertEqual(counts['fine_candidates'], len(fine))
        for _, row in fine.iterrows():
            centers = coarse[(coarse.Group == row.Group) & coarse.Passed]
            ranks = [int(rank) for rank in row.Source_Train_Ranks.split(',')]
            for rank in ranks:
                center = centers[centers.Train_Rank == rank].iloc[0]
                self.assertTrue((abs(row[stocks].astype(float)-center[stocks].astype(float)) <= 2).all())
        changed, _, _, _ = select_portfolio(train, validation * -1)
        pd.testing.assert_frame_equal(coarse[['Group', 'Train_Rank']+stocks+['Train_Sharpe']],
                                       changed[['Group', 'Train_Rank']+stocks+['Train_Sharpe']])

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
        for name, path in daily.groupby('Portfolio', sort=False):
            row = summary[summary.Portfolio == name].iloc[0]
            self.assertAlmostEqual(row.Cumulative_Return_Pct, (path.Value.iloc[-1] / 100 - 1) * 100, places=9)


if __name__=='__main__':
    unittest.main()
