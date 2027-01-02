"""Internal null-window probes and one-ply depth protection in v14."""

import unittest

import xq_native as xq

from arena.referee import Referee
from hl.layout import SIZE
from learn.model import engine
from tune.recipes import S156, read

PARENT = read("models/dev595/s156.txt", S156, SIZE + 8 + 588 + 225 + 1)
PADDED = PARENT + [0] * 250


class Scout(unittest.TestCase):
    def test_format_and_reset(self):
        for suffix in ([-1, 0], [4, 0], [0, -1], [0, 3], [1], [2, 1, 0]):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                engine(PADDED + suffix)
        # Keep both v12 scaling and a nonzero v13 phase table in the prefix.
        older = PARENT + [20] * 75 + [i % 7 for i in range(175)]
        g = xq.Game()
        g.push("b2b9")
        self.assertNotEqual(xq.model_score(g, older), xq.model_score(g, PARENT))
        self.assertEqual(xq.model_score(g, older + [2, 2]), xq.model_score(g, older))
        for model in (PARENT, older):
            expected = engine(model).run(g, 6000, 5)
            for v in (model, model + [0] * (len(PADDED) + 2 - len(model))):
                trial = engine(older + [1, 2])
                trial.run(g, 6000, 5)
                trial.configure(v)
                self.assertEqual(trial.run(g, 6000, 5), expected)

    def test_scout_scope(self):
        g = xq.Game()
        for opts in (
            dict(depth=2), dict(multi=2), dict(ordering=False),
            dict(prune=False), dict(iterative=False),
        ):
            args = dict(nodes=4500, depth=5) | opts
            self.assertEqual(
                engine(PADDED + [1, 0]).run(g, **args), engine(PARENT).run(g, **args)
            )
        # After two complete iterations, depth three has internal nodes
        # with at most two plies left. The threshold is inclusive.
        control = engine(PARENT).run(g, depth=3)
        self.assertEqual(engine(PADDED + [3, 0]).run(g, depth=3), control)
        self.assertNotEqual(engine(PADDED + [2, 0]).run(g, depth=3), control)

    def test_reduction_scope(self):
        g = xq.Game()
        control, root, all_nodes = [engine(PADDED + [0, v]) for v in range(3)]
        # Before depth four, a reduced root child has too little depth
        # to reduce another move. Only at five can an internal pair do so.
        for depth in (3, 4, 5):
            reports = []
            for e in (control, root, all_nodes):
                e.clear()
                reports.append(e.run(g, depth=depth))
            self.assertEqual(reports[0] == reports[1], depth < 4)
            self.assertEqual(reports[1] == reports[2], depth < 5)
        self.assertEqual([r["nodes"] for r in reports], [9564, 8738, 11241])
        # Without pruning there is no reduced entry to protect.
        for e in (control, root, all_nodes):
            e.clear()
        plain = control.run(g, 3000, 6, prune=False)
        for e in (root, all_nodes):
            self.assertEqual(e.run(g, 3000, 6, prune=False), plain)

    def test_interrupted_inner_and_root_research(self):
        # h2e2 probes at +72 against +71. Its full re-search includes
        # b9c7, which probes at -120 but verifies at -80 for Black.
        g = xq.Game()
        trial = PADDED + [2, 0]
        previous = engine(trial).run(g, depth=4)["lines"][0]
        self.assertEqual(previous[1][0], "b2e2")
        for nodes in (6283, 7150, 7362, 7363, 9117):
            r = engine(trial).run(g, nodes, 5)
            self.assertEqual((r["nodes"], r["depth"]), (nodes, 4))
            self.assertEqual(r["lines"][0], previous)
        pv = ["h2e2", "b9c7", "b0c2", "h7e7", "i0i1"]
        for nodes, d, exact in ((9118, 4, False), (9889, 5, True)):
            r = engine(trial).run(g, nodes, 5)
            self.assertEqual((r["nodes"], r["depth"]), (nodes, d))
            self.assertEqual(r["lines"][0], (80, pv, exact))
        ref = Referee()
        for move in pv:
            ref.push(move)
