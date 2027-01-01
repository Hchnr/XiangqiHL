import random
import unittest
from importlib.util import find_spec

import xq_native as xq

from hl.layout import SIZE
from learn.model import engine
from tests.vectors import PERFT
from tune.recipes import S70, S156, read, window_variants


def index(board, red):
    def force(own):
        return min(4, 2 * own.count("R") + own.count("N") + own.count("C"))

    own = board if red else board.swapcase()
    return 3 * (5 * force(own) + force(own.swapcase())) + min(2, own.count("P"))


class MaterialScale(unittest.TestCase):
    def test_frozen_models(self):
        for filename, sha, base, parent, length in (
            (
                "scale",
                "41bb7f6b7e6d244cbb173b0d292d7ab1fa347a51bd7508e3e5b5e98b30bd1efb",
                "s156", S156, SIZE + 8 + 588 + 225 + 1,
            ),
            (
                "scale70",
                "d5f73d245b33a4aa67577b67dc0799052b5964dc19ac674dc316f8652ec5b8a6",
                "s70", S70, SIZE + 6,
            ),
        ):
            v = read(f"models/dev595/{filename}.txt", sha, SIZE + 8 + 588 + 225 + 1 + 75)
            old = read(f"models/dev595/{base}.txt", parent, length)
            self.assertEqual(v[:length], old)
            self.assertFalse(any(v[length:-75]))
            self.assertTrue(any(v[-75:]))
            engine(v)

    def test_side_counts_and_rounding(self):
        # The sign is relative to Red, even when Black is on move.
        rng = random.Random(70156)
        table = [rng.randint(-256, 256) for _ in range(75)]
        older = window_variants()[1][156][1]
        seen = set()
        for fen in PERFT:
            g = xq.Game(fen)
            for _ in range(30):
                board, turn, *_ = g.fen().split()
                score = xq.model_score(g, older)
                ahead = score >= 0 if turn == "w" else score <= 0
                i = index(board, ahead)
                if score:
                    seen.add((turn, ahead))
                want = int(score * (256 + table[i]) / 256)
                self.assertEqual(xq.model_score(g, older + table), want)
                if g.verdict()[0] != "*":
                    break
                g.push(rng.choice(g.legal()))
        self.assertEqual(len(seen), 4)

    def test_padding_bounds_and_reset(self):
        older = window_variants()[1][156][1]
        pad = [0] * 75
        for tail in (pad[1:], pad + [0], pad[:-1] + [-257], [257] + pad[1:]):
            with self.assertRaises(ValueError):
                engine(older + tail)
        with self.assertRaisesRegex(ValueError, "root pvs"):
            engine(older[:-1] + [2] + pad)
        g = xq.Game()
        g.push("b0a2")
        ref = engine(older).run(g, nodes=4096, depth=64)
        trial = engine(older + [-256] * 75)
        self.assertEqual(xq.model_score(g, older + [-256] * 75), 0)
        trial.run(g, nodes=4096, depth=64)
        for v in (older, older + pad):
            trial.configure(v)
            self.assertEqual(trial.run(g, nodes=4096, depth=64), ref)
        s70 = read("models/dev595/s70.txt", S70, SIZE + 6)
        trial.configure(s70)
        self.assertEqual(trial.run(g), engine(s70).run(g))


@unittest.skipUnless(find_spec("numpy"), "requires NumPy")
class ScaleFit(unittest.TestCase):
    def test_balance_projection(self):
        import numpy as np
        from tune.scale import indices

        # Manually recompute the forces and pawn counts from each board.
        games = [xq.Game(fen) for fen in PERFT]
        bins = np.array([xq.balance_indices(g) for g in games])
        for sign in (1, -1):
            expected = [index(g.fen().split()[0], sign > 0) for g in games]
            self.assertEqual(indices(bins, np.full(len(games), sign)).tolist(), expected)

    def test_held_labels_do_not_fit(self):
        import numpy as np
        from tune.scale import fit

        games = np.arange(160)
        meta = np.zeros((160, 11))
        score = np.full(160, 500.0)
        bins = np.zeros((160, 2), dtype=int)
        bins[games % 8 == 0] = 224
        a, info = fit(games, meta, score, bins)
        self.assertEqual((info["train"], info["held"]["n"]), (140, 20))
        self.assertLess(a[0], 0)
        self.assertFalse(any(a[1:]))
        meta[games % 8 == 0, 4] = 1
        b, changed = fit(games, meta, score, bins)
        self.assertEqual(a, b)
        self.assertNotEqual(info["held"], changed["held"])
