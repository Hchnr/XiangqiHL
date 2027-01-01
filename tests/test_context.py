import unittest
from importlib.util import find_spec

if find_spec("numpy") is None:
    raise unittest.SkipTest("requires requirements-learn.txt for training tests")

import numpy as np
import xq_native as xq

from arena.referee import State, decode
from hl.layout import PRIOR, SIZE, SOURCE, V4
from tune.context import CONTEXT, STATIC, features, fit, group, packed, target_counts


class ContextTest(unittest.TestCase):
    def test_teacher_and_rival(self):
        game = xq.Game()
        board = State.parse(game.fen()).board
        moves = xq.quiet_context(game)
        second, rival, first = list(moves)[:3]
        lines = [(91, [first], True), (47, [second], True)]
        (count, ix, other, gap), rows = group(game, board, lines, rival)
        self.assertEqual((count, ix, other, gap), (len(moves), 2, 1, 44))
        self.assertEqual(rows[3:7], [STATIC + k for k in moves[first]])
        self.assertEqual(rows[7:10], list(features(board[decode(second)[0]], second)))
        lines[1] = (47, [second], False)
        self.assertEqual(group(game, board, lines, first)[0][1:], (-1, -1, 0))
        lines[0] = (91, [first], False)
        self.assertIsNone(group(game, board, lines, rival))

    def test_target_mass(self):
        meta = np.array([[1, 3, -1, 2, 0], [1, 2, -1, -1, 0], [1, 2, -1, 1, 45]])
        x = np.arange(7)[None, :]
        hard = target_counts(meta, x, False)
        soft = target_counts(meta, x, True)
        np.testing.assert_array_equal(hard[:7], [1, 0, 0, 1, 0, 1, 0])
        share = 1 / (1 + np.e)
        np.testing.assert_allclose(soft[:7], [0.5, 0, 0.5, 1, 0, 1 - share, share])
        self.assertAlmostEqual(soft.sum(), 3)

    def test_held_games_do_not_change_fit(self):
        meta = np.array([[8, 2, -1, 1, 0], [9, 2, -1, 1, 90]])
        x = np.arange(28).reshape(4, 7)
        weights = fit(meta, x, True)
        self.assertGreater(weights[x[2, 0]], weights[x[3, 0]])
        x[:2] = x[2:][::-1]
        meta[0, -1] = 90
        np.testing.assert_array_equal(weights, fit(meta, x, True))

    def test_only_quiet_order_changes(self):
        base = list(range(SIZE + 6))
        w = -np.arange(STATIC + CONTEXT)
        v = packed(base, w)
        self.assertEqual(v[:PRIOR], base[:PRIOR])
        self.assertEqual(v[V4:SOURCE], base[V4:SOURCE])
        self.assertEqual(v[SIZE:SIZE + 8], base[SIZE:] + [0, 0])
        self.assertEqual(v[PRIOR:V4] + v[SOURCE:SIZE] + v[SIZE + 8:], w.tolist())
        with self.assertRaises(ValueError):
            packed(base, w[1:])
