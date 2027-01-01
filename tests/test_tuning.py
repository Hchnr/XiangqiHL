"""Regression tests for the optional v6 search controls."""

import unittest
from pathlib import Path

import xq_native as xq
from learn.model import engine
from tests.test_rules import at
from tests.vectors import A, B, C

BASE = list(map(int, Path("models/hl600/selected.txt").read_text().split()))
ROOT = [5, 3, 0, 0]
ALL = [5, 2, 10, 1]


class SearchTuning(unittest.TestCase):
    def test_shape_and_bounds(self):
        for suffix in (
            [5],
            [5, 2, 0],
            [5, 2, 0, 0, 0],
            [-1, 2, 0, 0],
            [65, 2, 0, 0],
            [0, 3, 0, 0],
            [1, 1, 0, 0],
            [1, 9, 0, 0],
            [0, 0, -1, 0],
            [0, 0, 65, 0],
            [0, 0, 0, 2],
        ):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                engine(BASE + suffix)

    def test_reset_and_compatibility(self):
        current = engine(BASE + ALL)
        current.run(xq.Game(), nodes=2000, depth=64)
        for model in (BASE, BASE + [0] * 4):
            current.configure(model)
            reference = engine(BASE)
            for fen in (xq.START, A, B, C):
                opts = dict(nodes=4000, depth=64)
                self.assertEqual(
                    current.run(xq.Game(fen), **opts),
                    reference.run(xq.Game(fen), **opts),
                )

    def test_root_reduction_scope(self):
        def compare(**opts):
            return [engine(v).run(xq.Game(), **opts) for v in (BASE, BASE + ROOT)]

        for opts in (
            dict(depth=2),
            dict(depth=3, multi=3),
            dict(depth=3, iterative=False),
            dict(depth=3, ordering=False),
            dict(depth=3, force="b2e2"),
        ):
            self.assertEqual(*compare(**opts))
        before, after = compare(depth=3)
        self.assertLess(after["nodes"], before["nodes"])
        self.assertEqual(after["lines"][0], before["lines"][0])
        for line in after["lines"][1:]:
            self.assertFalse(line[2])

    def test_tactics_and_terminal_history(self):
        for suffix in (ALL, ROOT, [0, 0, 5, 0], [0, 0, 0, 1]):
            e = engine(BASE + suffix)
            self.assertEqual(e.run(xq.Game(A), depth=3)["lines"][0][0], 29999)
            forced = e.run(xq.Game(B), depth=3, force="a4e4")
            self.assertEqual(forced["lines"][0][1][:2], ["a4e4", "b6e6"])
            self.assertNotEqual(
                e.run(xq.Game(C), nodes=32000, depth=64)["lines"][0][1][0], "b3b7"
            )
            for fen in (at(xq.START, 119), at(xq.START, 120)):
                opts = dict(depth=3, multi=128)
                self.assertEqual(e.run(xq.Game(fen), **opts)["lines"][0][0], 0)

    def test_no_pruning(self):
        for fen in (xq.START, A, B, C):
            opts = dict(depth=2, prune=False, qsearch=False, multi=128)
            self.assertEqual(
                engine(BASE).run(xq.Game(fen), **opts),
                engine(BASE + ALL).run(xq.Game(fen), **opts),
            )
