import random
import unittest
from importlib.util import find_spec
from pathlib import Path

import xq_native as xq

from learn.model import engine
from tests.vectors import PERFT


def indices(fen):
    board = fen.split()[0]

    def index(b):
        officers = 5 * b.count("R") + b.count("N") + b.count("C")
        pawns = min(2, b.count("P"))
        return (3 * officers + pawns) * 5 + b.count("a") + b.count("b")

    return [index(board), index(board.swapcase())]


class Balance(unittest.TestCase):
    def test_counts_and_perspective(self):
        self.assertEqual(xq.BALANCE_BINS, 225)
        self.assertEqual(xq.balance_indices(xq.Game()), [224, 224])
        rng = random.Random(17877)
        old = list(map(int, Path("models/dev595/soft.txt").read_text().split()))
        table = [rng.randrange(-100, 101) for _ in range(225)]
        for fen in PERFT:
            game = xq.Game(fen)
            for _ in range(25):
                state = game.fen()
                red, black = indices(state)
                self.assertEqual(xq.balance_indices(game), [red, black])
                sign = 1 if state.split()[1] == "w" else -1
                expected = xq.model_score(game, old) + sign * (table[red] - table[black])
                self.assertEqual(xq.model_score(game, old + table), expected)
                if game.verdict()[0] != "*":
                    break
                game.push(rng.choice(game.legal()))

    def test_padding_bounds_and_reset(self):
        v = list(map(int, Path("models/dev595/soft.txt").read_text().split()))
        padded = v + [0] * 225
        for bad in (padded[:-1], padded + [0] * 32, padded[:-1] + [2001]):
            with self.assertRaises(ValueError):
                engine(bad)
        ref = engine(v)
        trial = engine(v + list(range(225)))
        trial.run(xq.Game(), nodes=1500)
        for model in (padded, v):
            trial.configure(model)
            ref.clear()
            for fen in PERFT:
                g = xq.Game(fen)
                self.assertEqual(trial.run(g, nodes=2048), ref.run(g, nodes=2048))


@unittest.skipUnless(find_spec("numpy"), "requires NumPy")
class BalanceFit(unittest.TestCase):
    def test_captures_in_leaf_not_played_game(self):
        import numpy as np
        from tune.balance import indices as leaf_indices

        opening = [dict(moves=[], family_id="test")]
        game = xq.Game()
        game.push("a0a1")
        record = dict(
            index=0, family="test", moves=["a0a1"], final=game.fen(),
            labels=[(0, "phase", 0, 3, [(42, ["b2b9"], True)])],
        )
        leaves = leaf_indices(opening, [record], np.array([[0, 0]]))
        self.assertEqual(leaves.tolist(), [[224, 209]])

    def test_held_games_and_equal_counts(self):
        import numpy as np
        from tune.balance import fit

        g = np.array([0, 1, 1, 3, 8, 9])
        m = np.zeros((6, 11))
        m[:, 4] = [1, 1, -1, 1, -1, -1]
        b = np.array([[1, 2], [1, 2], [2, 1], [3, 3], [2, 1], [4, 4]])
        table, report = fit(g, m, np.zeros(6), b)
        self.assertEqual(report["train"], 4)
        self.assertEqual(table[1], -table[2])
        self.assertGreater(table[1], 0)
        self.assertFalse(any(table[3:]))
        m[g % 8 == 0, 4] *= -1
        other, check = fit(g, m, np.zeros(6), b)
        self.assertEqual(table, other)
        self.assertNotEqual(report["held"], check["held"])
