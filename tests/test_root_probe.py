import unittest

import xq_native as xq

from hl.layout import SIZE
from learn.model import engine
from tune.recipes import S70, read


SAMPLE = "2rak1b2/4a2cr/4b1n2/1C3R3/1c1np1p1p/2P6/4P1P1P/4B1N1C/4A4/RNBAK4 w - - 0 18"
REJECT = "r1bak2r1/4a4/2n1b3n/4p3C/P8/2p1P1B2/R8/1cN4cB/4C4/3AKA1R1 w - - 1 19"


class RootProbe(unittest.TestCase):
    def setUp(self):
        self.control = read("models/dev595/s70.txt", S70, SIZE + 6)
        self.padded = self.control + [0] * (2 + 588 + 225)
        self.trial = self.padded + [1]

    def test_format_and_guards(self):
        for value in (-1, 2):
            with self.assertRaisesRegex(ValueError, "root pvs"):
                engine(self.padded + [value])
        g = xq.Game(SAMPLE)
        for options in (
            dict(depth=2), dict(multi=2), dict(force="a0a5"),
            dict(ordering=False), dict(prune=False), dict(iterative=False),
        ):
            with self.subTest(options=options):
                args = dict(nodes=3500, depth=4) | options
                self.assertEqual(
                    engine(self.trial).run(g, **args), engine(self.control).run(g, **args)
                )

    def test_zero_and_reconfigure(self):
        # A nonzero v10 table must survive v11 padding, even after a trial.
        older = self.padded[:-225] + list(range(225))
        game = xq.Game(SAMPLE)
        trial = engine(self.trial)
        trial.run(game, 3500, 4)
        for profile in (older + [0], self.control, self.padded + [0]):
            trial.configure(profile)
            baseline = older if profile[:-1] == older else self.control
            self.assertEqual(trial.run(game, 3500, 4), engine(baseline).run(game, 3500, 4))

    def test_interrupted_research(self):
        # At depth four two different probes raise alpha. Only publish
        # each alternative once its full-window re-search has returned.
        for budget, expected, exact in (
            (1274, "f6g6", True), (1625, "f6g6", True),
            (1626, "f6h6", False), (2079, "f6h6", False),
            (2080, "a0a5", False),
        ):
            r = engine(self.trial).run(xq.Game(SAMPLE), budget, 4)
            self.assertEqual((r["nodes"], r["depth"]), (budget, 3))
            _, pv, flag = r["lines"][0]
            self.assertEqual((pv[0], flag), (expected, exact))
        # This probe scores -399 against -421 but verifies at -424.
        for budget in (805, 946, 947, 1500):
            r = engine(self.trial).run(xq.Game(REJECT), budget, 3)
            score, pv, _ = r["lines"][0]
            self.assertEqual((score, pv[0]), (-421, "e4e5"))
