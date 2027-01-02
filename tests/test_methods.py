import unittest

import xq_native as xq

from hl.layout import initial, METHODS, V4, EXTRA
from learn.model import engine
from tests.vectors import A, B, C
from tests.test_rules import LONG, at


class Methods(unittest.TestCase):
    def test_exchange(self):
        self.assertEqual(xq.exchange(xq.Game(), "b2b9"), -50)
        self.assertEqual(xq.exchange(xq.Game(), "h2h9"), -50)
        with self.assertRaises(ValueError):
            xq.exchange(xq.Game(), "b2b8")

    def test_exchange_thresholds(self):
        # After a8a7 the five replies on a7 alternate the estimated gain
        # between 900 and 800. The last recapture changes the result.
        chain = "1nb1k4/r3a4/6cC1/P8/9/9/9/9/R8/4K4 b"
        self.assertEqual(xq.exchange(xq.Game(chain), "a8a7"), -900)
        for fen in (xq.START, A, B, C, chain):
            with self.subTest(fen=fen):
                game = xq.Game(fen)
                self.assertEqual(xq.verify_exchange(game), len(game.legal()))

    def test_recapture_sources(self):
        # verify_exchange compares the chosen source with the first cheapest
        # legal capture, even when a different source gives the same gain.
        for fen, target, sources in (
            ("4k4/9/9/9/9/4p4/9/3N1N3/9/3K5 w", "e4", "d2 f2"),
            # The first horse is blocked, then pinned to its general.
            ("4k4/9/9/9/9/4p4/3R5/3N1N3/9/3K5 w", "e4", "f2"),
            ("4k4/3r5/9/9/9/4p4/9/3N1N3/9/3K5 w", "e4", "f2"),
            ("4k4/9/9/9/9/9/9/4r4/9/2BK2B2 w", "e2", "c0 g0"),
            ("4k4/9/9/9/9/9/9/4r4/3R5/2BK2B2 w", "e2", "g0"),
            # Either advisor or the general can take the checking pawn.
            ("5k3/9/9/9/9/9/9/9/4p4/3AKA3 w", "e1", "d0 e0 f0"),
            # Two sideways pawn captures and one forward outrank the horse.
            ("4k4/9/9/9/4p4/3pPp3/6n2/9/9/3K5 b", "e4", "g3 d4 f4 e5"),
        ):
            with self.subTest(fen=fen):
                game = xq.Game(fen)
                moves = game.legal()
                self.assertEqual(
                    [m[:2] for m in moves if m[2:] == target], sources.split()
                )
                self.assertEqual(xq.verify_exchange(game), len(moves))

    def test_escape_targets_respect_pins(self):
        from arena.referee import State, legal

        # The black horse attacks a more valuable rook on g8, but it
        # cannot leave e7 if that exposes its general to the e0 rook.
        for palace, pinned in (("4k4", True), ("5k3", False)):
            for row, checked in (("9", False), ("3r5", True)):
                fen = f"{palace}/6R2/4n4/{row}/9/9/9/9/9/3KR4 w"
                g = xq.Game(fen)
                self.assertEqual(g.state()[3], checked)
                self.assertEqual("e7g8" in legal(State.parse(fen).board, False), not pinned)
                # Compare the optimized map against every legal enemy move,
                # including when the side whose pieces we score is in check.
                self.assertEqual(xq.verify_exchange(g), len(g.legal()))

    def test_individual_and_combined(self):
        for i in range(len(METHODS) + 1):
            v = initial()
            if i == len(METHODS):
                v[V4:EXTRA] = [1] * len(METHODS)
            else:
                v[V4 + i] = 1
            e = engine(v)
            self.assertEqual(e.run(xq.Game(A), depth=2)["lines"][0][0], 29999)
            self.assertEqual(
                e.run(xq.Game(B), depth=2, force="a4e4")["lines"][0][1][1], "b6e6"
            )
            self.assertNotEqual(
                e.run(xq.Game(C), nodes=32000, depth=64)["lines"][0][1][0], "b3b7"
            )
            for fen in (xq.START, LONG, at(xq.START, 119)):
                g = xq.Game(fen)
                e.clear()
                r = e.run(g, nodes=2000, depth=64)
                self.assertTrue(r["nodes"] == 2000 or r["depth"] == 64)
                for a in r["lines"][0][1]:
                    g.push(a)
                e.clear()
                self.assertEqual(r, e.run(xq.Game(fen), nodes=2000, depth=64))

    def test_full_width(self):
        all_on = initial()
        all_on[V4:EXTRA] = [1] * len(METHODS)
        for fen in (xq.START, A, B, C):
            a, b = (
                engine(v).run(
                    xq.Game(fen),
                    depth=2,
                    prune=False,
                    qsearch=False,
                    iterative=False,
                    multi=128,
                )
                for v in (initial(), all_on)
            )

            def scores(r):
                return {pv[0]: score for score, pv, exact in r["lines"]}

            self.assertEqual(scores(a), scores(b))
