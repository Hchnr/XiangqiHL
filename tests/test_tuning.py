"""Regression tests for the optional v6 and v7 search controls."""

import unittest
from pathlib import Path

import xq_native as xq
from learn.model import engine
from tests.test_rules import at
from tests.vectors import A, B, C

BASE = list(map(int, Path("models/hl600/selected.txt").read_text().split()))
ROOT = [5, 3, 0, 0]
ALL = [5, 2, 10, 1]
S46 = list(map(int, Path("models/dev595/s46.txt").read_text().split()))


class SearchTuning(unittest.TestCase):
    def test_static_cache_collision(self):
        search = engine(S46)
        slots, scores = set(), set()
        # Two different children share the low 14 bits of the placement key.
        # Alternate them without clearing the table and force the static leaf.
        for red, black in (("a0a2", "h7c7"), ("c0a2", "b7b6")) * 2:
            game = xq.Game()
            game.push(red)
            game.push(black)
            slots.add(game.captures()[-1] % 16384)
            direct = xq.model_score(game, S46)
            scores.add(direct)
            game.pop()
            report = search.run(
                game, depth=1, force=black, prune=False, qsearch=False, table=False
            )
            self.assertEqual(report["lines"][0][0], -direct)
        self.assertEqual(len(slots), 1)
        self.assertEqual(len(scores), 2)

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

    def test_experiment_shape_and_reset(self):
        for extra in ([-1, 0], [5, 0], [0, -1], [0, 2], [0, 0, 0]):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                engine(S46 + extra)
        for model in (BASE, S46, S46 + [0, 0]):
            probe = engine(S46 + [3, 1])
            probe.run(xq.Game(C), depth=1, force="b3b7")
            probe.configure(model)
            reference = engine(BASE if model == BASE else S46)
            for fen in (C, xq.START, B):
                opts = dict(nodes=12000, depth=64)
                self.assertEqual(
                    probe.run(xq.Game(fen), **opts), reference.run(xq.Game(fen), **opts)
                )

    def test_quiet_mate_at_horizon(self):
        from arena.referee import Referee

        game = xq.Game(C)
        opts = dict(depth=1, force="b3b7")
        baseline = engine(S46).run(game, **opts)
        self.assertGreater(baseline["lines"][0][0], 0)
        self.assertEqual(baseline, engine(S46 + [1, 0]).run(game, **opts))
        for mode in (2, 3, 4):
            e = engine(S46 + [mode, 0])
            report = e.run(game, **opts)
            score, pv, exact = report["lines"][0]
            self.assertEqual((score, pv, exact), (-29998, ["b3b7", "a4e4"], True))
            self.assertEqual((report["nodes"], report["qnodes"]), (3, 2))
            ref = Referee(C)
            for m in pv:
                ref.push(m)
            self.assertEqual(ref.verdict()[:2], ("1-0", "checkmate"))
            # Mate on ply 120 takes priority. A draw one ply earlier is final.
            self.assertEqual(e.run(xq.Game(at(C, 118)), **opts)["lines"][0][0], score)
            self.assertEqual(e.run(xq.Game(at(C, 119)), **opts)["lines"][0][0], 0)
            short = e.run(game, **opts, nodes=2)
            self.assertEqual((short["nodes"], short["depth"]), (2, 0))
            self.assertEqual(short["lines"], [(0, ["b3b7"], False)])
            # From b6 the rook can block the cannon check by playing b6e6.
            safe = e.run(game, depth=1, force="b3b6")
            self.assertGreater(safe["lines"][0][0], -29000)
            no_q = dict(**opts, qsearch=False)
            self.assertEqual(
                engine(S46).run(game, **no_q), engine(S46 + [mode, 0]).run(game, **no_q)
            )

    def test_unsuccessful_probe_preserves_capture_search(self):
        original = engine(S46).run(xq.Game(), depth=1)
        for probe in (1, 2, 3, 4):
            self.assertEqual(engine(S46 + [probe, 0]).run(xq.Game(), depth=1), original)

    def test_penalty_only_applies_when_enabled(self):
        from hl.layout import METHODS, V4

        v = S46.copy()
        v[-2] = 1  # Skip ordinary quiets after the first move at depth one.

        def search(flag):
            return engine(v + [0, flag]).run(xq.Game(B), nodes=4000, depth=64)

        self.assertNotEqual(search(0), search(1))
        v[V4 + METHODS.index("penalty")] = 0
        self.assertEqual(search(0), search(1))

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
