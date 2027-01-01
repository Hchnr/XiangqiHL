"""The v13 correction uses both forces and exact, uncapped piece counts."""

import random
import unittest
from importlib.util import find_spec

import xq_native as xq

from hl.layout import EXTRA, SIZE, SOURCE
from learn.model import engine
from tests.vectors import PERFT
from tune.recipes import S156, read

PARENT = read("models/dev595/s156.txt", S156, SIZE + 8 + 588 + 225 + 1)
PHASE = read(
    "models/dev595/phase.txt",
    "393fabd8d860efb9280314531dd4283a8a79813a1696b47a67cba0256bb16a42",
    len(PARENT) + 75 + 175,
)


def force(board):
    return min(4, 2 * board.count("R") + board.count("N") + board.count("C"))


def expected(board, table):
    row = 5 * force(board) + force(board.swapcase())
    return sum(board.count(c) * table[7 * row + i] for i, c in enumerate("RNCPABK"))


class Phase(unittest.TestCase):
    def test_counts_then_scale(self):
        rng = random.Random(34590)
        table = [rng.randint(-300, 300) for _ in range(175)]
        scale = [rng.randint(-256, 256) for _ in range(75)]
        # Even without the v5 relation features, all counts must be available.
        flat = PARENT.copy()
        flat[EXTRA:SOURCE] = [0] * (SOURCE - EXTRA)
        for fen in PERFT:
            g = xq.Game(fen)
            for _ in range(55):
                board, turn, *_ = g.fen().split()
                sign = 1 if turn == "w" else -1
                change = expected(board, table) - expected(board.swapcase(), table)
                for parent in (PARENT, flat):
                    before = sign * xq.model_score(g, parent)
                    score = before + change
                    ahead = board if score >= 0 else board.swapcase()
                    i = 3 * (5 * force(ahead) + force(ahead.swapcase()))
                    delta = scale[i + min(2, ahead.count("P"))]
                    want = sign * int(score * (256 + delta) / 256)
                    self.assertEqual(xq.model_score(g, parent + scale + table), want)
                if g.verdict()[0] != "*":
                    break
                g.push(rng.choice(g.legal()))

    def test_phase_reverses_the_lead(self):
        # Red has a rook, Black a horse. Flip the lead before selecting
        # the scale row, then halve the resulting Black advantage.
        scale, table = [0] * 75, [0] * 175
        table[7 * (5 * 2 + 1)] = -1500
        scale[3 * (5 * 1 + 2)] = -128
        for turn, sign in (("w", 1), ("b", -1)):
            g = xq.Game(f"5k3/9/9/7n1/9/9/R8/9/9/3K5 {turn} - - 0 1")
            self.assertEqual(xq.model_score(g, PARENT), sign * 733)
            self.assertEqual(xq.model_score(g, PARENT + scale + table), -sign * 383)

    def test_frozen_padding_bounds_and_reset(self):
        self.assertEqual(PHASE[:-175], PARENT + [0] * 75)
        self.assertTrue(any(PHASE[-175:]))
        self.assertLessEqual(max(map(abs, PHASE[-175:])), 100)
        for bad in (PHASE[:-1], PHASE + [0], PHASE[:-1] + [2001]):
            with self.assertRaises(ValueError):
                engine(bad)
        for i in (len(PARENT), len(PARENT) + 74):
            invalid = PHASE.copy()
            invalid[i] = 257
            with self.assertRaisesRegex(ValueError, "material scale"):
                engine(invalid)
        scaled = PARENT + list(range(75))
        trial = engine(PHASE)
        g = xq.Game()
        g.push("b2b9")
        for v, ref in ((scaled, scaled), (PARENT, PARENT), (scaled + [0] * 175, scaled)):
            trial.configure(PHASE)
            trial.run(g, 4096, 64)
            trial.configure(v)
            self.assertEqual(trial.run(g, 4096, 64), engine(ref).run(g, 4096, 64))


@unittest.skipUnless(find_spec("numpy"), "requires NumPy")
class PhaseFit(unittest.TestCase):
    def test_leaf_captures_and_equal_force(self):
        import numpy as np
        from tune.balance import indices
        from tune.phase import features, measure

        game = xq.Game()
        game.push("a0a1")
        record = dict(
            index=0, family="test", moves=["a0a1"], final=game.fen(),
            labels=[(0, "phase", 0, 3, [(42, ["b2b9"], True)])],
        )
        rows = indices(
            [dict(moves=[], family_id="test")], [record], np.array([[0, 0]]), measure
        )
        self.assertEqual(rows[0, :2].tolist(), [224, 209])
        x = features(rows[:, 2:])
        self.assertEqual(np.flatnonzero(x).tolist(), [7 * 24 + 1])
        self.assertEqual(x[0, 7 * 24 + 1], 1)

    def test_held_results_do_not_affect_fit(self):
        import numpy as np
        from tune.phase import fit

        games = np.arange(160)
        meta = np.zeros((len(games), 11))
        counts = np.tile([1, 0, 0, 3, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1], (len(games), 1))
        score = np.full(len(games), 240.0)
        table, report = fit(games, meta, score, counts)
        self.assertTrue(any(table))
        self.assertEqual((report["train"], report["held"]["n"]), (140, 20))
        meta[games % 8 == 0, 4] = 1
        other, changed = fit(games, meta, score, counts)
        self.assertEqual(table, other)
        self.assertNotEqual(report["held"], changed["held"])
