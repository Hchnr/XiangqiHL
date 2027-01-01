import unittest

from importlib.util import find_spec

if find_spec("numpy") is None:
    raise unittest.SkipTest("requires requirements-learn.txt for training tests")

import numpy as np

from tune.limit import sample
from tune.material import estimate
from tune.pooled import features, rank_metrics, subset


class PooledTest(unittest.TestCase):
    def test_last_quiet_ply_repetition(self):
        # The final cycle of HL300 training game 1401. A check loses by
        # repetition on 120, whereas the recorded general move draws.
        fen = "9/2Rka4/5a3/9/6b2/3r5/9/9/9/5K3 b - - 112 187"
        moves = "d8d9 c8c9 d9d8 c9c8 d8d9 c8c9 d9d8 f0f1".split()
        record = dict(
            final="2R6/3ka4/5a3/9/6b2/3r5/9/9/5K3/9 b - - 120 191",
            result="1/2-1/2",
            reason="limit",
        )
        game, force, truth, events = sample(moves, record, initial=fen)
        self.assertEqual((game.fen().split()[4], force), ("118", "d9d8"))
        self.assertEqual(events, {"limit 1/2-1/2": 18, "repetition 0-1": 1})
        self.assertEqual((truth["c9c8"], truth["f0f1"], min(truth.values())), (29998, 0, 0))
        with self.assertRaises(AssertionError):
            sample(moves, dict(record, reason="repetition"), initial=fen)

    def test_material_split_by_game(self):
        rows = np.array(
            [[i, (i % 3) - 1, 80, i % 2, i % 3] for i in range(20)] * 2, dtype=float
        )
        delta, report = estimate(rows, 2)
        self.assertEqual((report["train"], report["held"]), (34, 6))
        self.assertTrue(any(delta))
        rows[rows[:, 0] % 8 == 0, 1] = 1
        repeat, other = estimate(rows, 2)
        self.assertEqual(delta, repeat)
        self.assertNotEqual(report["mse"], other["mse"])

    def test_uniform_ties(self):
        values = rank_metrics(
            np.zeros(10), np.array([3, 7]), np.array([0, 3]), np.array([-1, 4])
        )
        self.assertAlmostEqual(values["top5"], (1 + 5 / 7) / 2)
        self.assertEqual(values["disagreements"], 1)
        self.assertEqual(values["vs_fast"], 0.5)

    def test_rank_against_competitor(self):
        values = rank_metrics(
            np.array([2, 3, 2, 3, 4, 3, 1, 1, 0]),
            np.array([7, 2]),
            np.array([0, 7]),
            np.array([3, 1]),
        )
        self.assertEqual(values["top5"], 0.75)
        self.assertEqual(values["disagreements"], 2)
        self.assertEqual(values["vs_fast"], 0.5)

    def test_grouped_rows(self):
        m = np.array([(0, 3, 2), (8, 2, -1), (6, 4, 1), (0, 3, 1), (17, 2, 1)])
        x = np.arange(14 * 3).reshape(-1, 3)
        counts, start, rival, choices = subset(m, x, m[:, 0] % 8 != 0)
        np.testing.assert_array_equal(counts, [4, 2])
        np.testing.assert_array_equal(start, [0, 4])
        np.testing.assert_array_equal(rival, [1, 1])
        np.testing.assert_array_equal(choices, np.concatenate([x[5:9], x[12:14]]))

    def test_reflection(self):
        self.assertEqual(features("N", "b0c2"), features("n", "h9g7"))
        self.assertEqual(features("N", "b0c2"), features("N", "h0g2"))


if __name__ == "__main__":
    unittest.main()
