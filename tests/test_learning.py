import unittest
from tests.vectors import PERFT, A, B, C
from learn.model import engine, initial, weights, O
import xq_native as xq


class Learned(unittest.TestCase):
    def test_manual_baseline(self):
        profile = initial()
        for fen in PERFT:
            g = xq.Game(fen)
            for m in g.legal():
                g.push(m)
                self.assertEqual(xq.model_score(g, profile), xq.evaluate(g))
                self.assertEqual(
                    sum(a * b for a, b in zip(weights(profile), xq.features(g))),
                    xq.evaluate(g) * (1 if g.fen().split()[1] == "w" else -1),
                )
                g.pop()
            self.assertEqual(
                xq.Search().run(g, 2000, 64), engine(profile).run(g, 2000, 64)
            )

    def test_search_equivalence(self):
        p = initial()
        for k, v in dict(
            pvs=1, history=30, killer=1200, counter=500, position=4, check=300
        ).items():
            p[O[k]] = v
        e = engine(p)
        for fen in PERFT:
            g = xq.Game(fen)
            r = xq.Search().run(g, depth=3, qsearch=False, multi=128)
            values = {pv[0]: s for s, pv, _ in r["lines"]}
            for n in [1, 3, 128]:
                t = e.run(g, depth=3, qsearch=False, multi=n)
                self.assertEqual(
                    [s for s, _, _ in t["lines"][:n]], [s for s, _, _ in r["lines"][:n]]
                )
                for s, pv, exact in t["lines"][:n]:
                    self.assertTrue(exact)
                    self.assertEqual(values[pv[0]], s)

    def test_selective_in_check(self):
        p = initial()
        for k, v in dict(pvs=1, lmr=2, delta=50, mobility=1, tactical=1).items():
            p[O[k]] = v
        e = engine(p)
        self.assertEqual(e.run(xq.Game(A), depth=2)["lines"][0][0], 29999)
        self.assertEqual(
            e.run(xq.Game(B), depth=2, force="a4e4")["lines"][0][1][1], "b6e6"
        )
        self.assertNotEqual(
            e.run(xq.Game(C), nodes=32000, depth=64)["lines"][0][1][0], "b3b7"
        )
        for v in [[1], p + [1], [9999] * len(p)]:
            with self.assertRaises(ValueError):
                e.configure(v)
