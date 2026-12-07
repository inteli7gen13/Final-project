import unittest

import numpy as np

from grid_search import remainder_weight_grid, weight_grid
from sharpe_search import coarse_grid


class RemainderGridTests(unittest.TestCase):
    def test_three_percentage_points_matches_requested_grid(self):
        result = remainder_weight_grid(4, .03, .05, .35)
        np.testing.assert_allclose(result, coarse_grid() / 100, rtol=0, atol=1e-15)
        self.assertEqual(len(result), 2040)
        self.assertEqual(len(set(map(tuple, result))), 2040)
        self.assertTrue(((result >= .05) & (result <= .35)).all())
        np.testing.assert_allclose(result.sum(axis=1), 1)

    def test_remainder_need_not_be_on_grid_and_rotates(self):
        result = set(map(tuple, np.rint(remainder_weight_grid(4, .03, .05, .35) * 100).astype(int)))
        from itertools import permutations
        for weights in permutations((20, 23, 26, 31)):
            self.assertIn(weights, result)

    def test_default_ten_percent_grid_is_preserved(self):
        np.testing.assert_allclose(remainder_weight_grid(4, .1, .1, .4), weight_grid(4, 10, 1, 4))

    def test_invalid_parameters_and_impossible_bounds(self):
        for step, low, high in [(0,.05,.35), (-.03,.05,.35), (.03,.4,.35), (np.nan,.05,.35)]:
            with self.assertRaises(ValueError):
                remainder_weight_grid(4, step, low, high)
        self.assertEqual(remainder_weight_grid(4, .03, .05, .2).shape, (0, 4))


if __name__ == '__main__':
    unittest.main()
