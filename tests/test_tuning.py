"""Regression tests for the optional v6–v8 search controls."""

import unittest
from pathlib import Path

import xq_native as xq
from arena.referee import Referee
from learn.model import engine
from tests.test_rules import CHECKS, LONG, at
from tests.vectors import A, B, C, cases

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
            [0, 0, 0, 3],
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
        for extra in ([-1, 0], [17, 0], [0, -1], [0, 2], [0, 0, 0]):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                engine(S46 + extra)
        for model in (BASE, S46, S46 + [0, 0]):
            probe = engine(S46 + [8, 1])
            probe.run(xq.Game(C), depth=1, force="b3b7")
            probe.configure(model)
            reference = engine(BASE if model == BASE else S46)
            for fen in (C, xq.START, B):
                opts = dict(nodes=12000, depth=64)
                self.assertEqual(
                    probe.run(xq.Game(fen), **opts), reference.run(xq.Game(fen), **opts)
                )

    def test_quiet_mate_at_horizon(self):
        game = xq.Game(C)
        opts = dict(depth=1, force="b3b7")
        baseline = engine(S46).run(game, **opts)
        self.assertGreater(baseline["lines"][0][0], 0)
        self.assertEqual(baseline, engine(S46 + [1, 0]).run(game, **opts))
        for mode in range(2, 17):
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

    def test_first_quiet_mate_in_generation_order(self):
        # Both cannons can mate over the e7 horse. Keep the a-file cannon,
        # the first one in square order, even after generating the other.
        fen = "4k4/9/4N4/9/9/C7C/1r7/9/9/3K5 b - - 0 1"
        for move in ("a4e4", "i4e4"):
            ref = Referee(fen)
            ref.push("b3b7")
            ref.push(move)
            self.assertEqual(ref.verdict()[:2], ("1-0", "checkmate"))

        g = xq.Game(fen)
        g.push("b3b7")
        self.assertEqual(g.verify_undo(), len(g.legal()))
        g.pop()
        s156 = list(map(int, Path("models/dev595/s156.txt").read_text().split()))
        opts = dict(depth=1, force="b3b7")
        for model in (S46 + [3, 0], s156):
            e = engine(model)
            short = e.run(g, nodes=2, **opts)
            self.assertEqual(short["lines"], [(0, ["b3b7"], False)])
            report = e.run(g, nodes=3, **opts)
            self.assertEqual((report["nodes"], report["qnodes"]), (3, 2))
            self.assertEqual(report["lines"], [(-29998, ["b3b7", "a4e4"], True)])

    def test_quiet_check_forks_rook(self):
        # HL400 train game 994. Black can fork the general and rook after
        # Red takes on e4. Both evasions leave the rook on e4 exposed.
        fen = "2b1ka3/4a4/4b4/2N6/p5p1p/2B1r2R1/3r3nP/3AC4/9/2B1KA3 w - - 1 42"
        g = xq.Game(fen)
        opts = dict(depth=1, force="h4e4")
        old, new = S46 + [3, 0], S46 + [12, 0]
        self.assertEqual(engine(old).run(g, **opts)["lines"][0][0], 96)
        r = engine(new).run(g, **opts)
        pv = ["h4e4", "h3f2", "e0e1", "f2e4"]
        self.assertEqual(r["lines"], [(-1068, pv, True)])
        self.assertEqual((r["nodes"], r["qnodes"]), (30, 29))
        for mode in (14, 15, 16):
            self.assertEqual(engine(S46 + [mode, 0]).run(g, **opts), r)
        ref = Referee(fen)
        for m in pv[:2]:
            ref.push(m)
        self.assertEqual(set(ref.legal()), {"e0e1", "e0d0"})
        self.assertTrue(ref.state.check)
        for reply in ref.legal():
            ref.push(reply)
            self.assertIn("f2e4", ref.legal())
            ref.pop()
        short = engine(new).run(g, nodes=29, **opts)
        self.assertEqual((short["depth"], short["nodes"]), (0, 29))
        self.assertEqual(short["lines"], [(0, ["h4e4"], False)])
        for v in (old, new):
            v[0] = 0
        self.assertEqual(engine(old).run(g, **opts), engine(new).run(g, **opts))

    def test_extra_fork_after_evasion(self):
        from hl.layout import SIZE

        # HL400 train game 887. Moving the d2 horse uncovers a check
        # by the c2 horse and attacks the red horse on f6.
        fen = "3a1k3/9/9/5N3/9/9/5n3/2n1BA1p1/9/4KAB2 b - - 25 74"
        g = xq.Game(fen)
        old = list(map(int, Path("models/dev595/s156.txt").read_text().split()))
        new = old.copy()
        new[SIZE + 4] = 13
        opts = dict(depth=1, force="f3d2")
        pv = ["f3d2", "e0e1", "d2e4", "e1d1", "e4f6"]
        baseline = engine(old).run(g, **opts)
        self.assertEqual(baseline["lines"], [(511, pv[:2], True)])
        for mode in (14, 15, 16):
            entry_only = old.copy()
            entry_only[SIZE + 4] = mode
            self.assertEqual(engine(entry_only).run(g, **opts), baseline)
        report = engine(new).run(g, **opts)
        self.assertEqual(report["lines"], [(897, pv, True)])
        self.assertEqual((report["nodes"], report["qnodes"]), (11, 10))
        ref = Referee(fen)
        for move in pv[:3]:
            ref.push(move)
        self.assertTrue(ref.state.check)
        self.assertEqual(set(ref.legal()), {"e1e0", "e1d1", "e1f1"})
        for reply in ref.legal():
            ref.push(reply)
            self.assertIn("e4f6", ref.legal())
            ref.pop()
        short = engine(new).run(g, nodes=10, **opts)
        self.assertEqual((short["nodes"], short["depth"]), (10, 0))
        self.assertEqual(short["lines"], [(0, pv[:1], False)])
        # The second evasion now reaches the quiet limit, so the capture
        # can no longer justify playing the fork.
        near = xq.Game(fen.replace("25 74", "116 74"))
        self.assertEqual(engine(new).run(near, **opts)["lines"], [(511, pv[:2], True)])
        old[0] = new[0] = 1
        self.assertEqual(engine(old).run(g, **opts), engine(new).run(g, **opts))

    def test_switch_target_after_checking_capture(self):
        from hl.layout import METHODS, SIZE, V4

        parent = list(map(int, Path("models/dev595/s259.txt").read_text().split()))

        # Check by capture at 0, evade at -1, then take on another square
        # at -2. Mode 13 also sees the capture, but adds no quiet check here.
        def check(board, line, replies, modes):
            fen = board + " b - - 0 1"
            first, capture, take = line.split()
            ref = Referee(fen)
            ref.push(first)
            ref.push(capture)
            self.assertTrue(ref.state.check)
            self.assertEqual(set(ref.legal()), replies)
            for reply in replies:
                ref.push(reply)
                ref.push(take)
                self.assertFalse(ref.state.check)
                ref.pop()
                ref.pop()

            def search(mode, v=parent, nodes=0):
                v = v.copy()
                v[SIZE + 4] = mode
                return engine(v).run(xq.Game(fen), depth=1, force=first, nodes=nodes)

            base, switched = search(12), search(13)
            self.assertEqual(len(base["lines"][0][1]), 3)
            self.assertEqual(switched["lines"][0][1][-1], take)
            self.assertLess(switched["lines"][0][0], base["lines"][0][0])
            for mode in (14, 15, 16):
                with self.subTest(fen=fen, mode=mode):
                    self.assertEqual(search(mode), switched if mode in modes else base)
                    if mode in modes:
                        short = search(mode, nodes=switched["nodes"] - 1)
                        self.assertEqual(short["lines"], [(0, [first], False)])
                    # No effect at the depth limit or without the recapture filter.
                    for i, setting in ((0, 2), (V4 + METHODS.index("qrecap"), 0)):
                        v = parent.copy()
                        v[i] = setting
                        self.assertEqual(search(mode, v), search(12, v))

        check(
            "4ka3/3R5/2n6/9/9/9/9/9/9/3R1K3",
            "c7d9 d8d9 d9f9", {"e9e8"}, (14, 15, 16),
        )
        check(
            "n3k4/9/r8/1N7/9/9/9/9/9/5K3",
            "a9c8 b6c8 c8a7", {"e9e8", "e9d9"}, (15, 16),
        )
        check(
            "n2ak4/9/b5N2/1N7/9/9/3r5/9/9/5K3",
            "a9c8 b6c8 c8a7", {"d3d8"}, (14, 16),
        )
        check(
            "n2ak4/9/b4nN2/1N7/9/9/3r5/9/9/5K3",
            "a9c8 b6c8 c8a7", {"d3d8", "f7d8", "e9e8"}, (16,),
        )

    def test_profitable_capture_on_another_square(self):
        from hl.layout import METHODS, V4

        # HL300 train game 674. After Black's horse takes the rook on d6,
        # Red's cannon can take the other rook on a9 without being recaptured.
        fen = "r3kCb2/4n4/b6cr/3R2p1p/p6P1/9/P1P3P1c/N1C1B4/4A3R/2B1KA1N1 b - - 0 19"
        g = xq.Game(fen)
        old, new = S46 + [3, 0], S46 + [3, 0]
        new[-3] = 2
        opts = dict(depth=1, force="h7h0")
        prefix = ["h7h0", "e2g0", "e8d6"]
        baseline = engine(old).run(g, **opts)
        self.assertEqual(baseline["lines"], [(223, prefix, True)])
        # No check at -1. The new evasion scopes cannot grant a switch.
        for mode in (14, 15, 16):
            self.assertEqual(engine(S46 + [mode, 0]).run(g, **opts), baseline)
        r = engine(new).run(g, **opts)
        self.assertEqual(r["lines"], [(-492, prefix + ["f9a9"], True)])
        self.assertEqual((r["nodes"], r["qnodes"]), (7, 6))
        short = engine(new).run(g, nodes=6, **opts)
        self.assertEqual(short["lines"], [(0, ["h7h0"], False)])
        # The exception neither extends the horizon nor changes a model
        # with unrestricted captures.
        for i, setting in ((0, 2), (V4 + METHODS.index("qrecap"), 0)):
            a, b = old.copy(), new.copy()
            a[i] = b[i] = setting
            self.assertEqual(engine(a).run(g, **opts), engine(b).run(g, **opts))

    def test_protected_capture_still_pruned(self):
        # HL600 train game 1235. The horse can take the cannon on e2,
        # but the bishop can recapture. The net gain is just 50.
        fen = "2baka3/2n1c4/4c3b/P4PN1p/2pr5/3nC4/2P1P3P/N3C4/4A4/2B1KAB1R w - - 13 23"
        g = xq.Game(fen)
        old, new = S46 + [3, 0], S46 + [3, 0]
        new[-3] = 2
        opts = dict(depth=1, force="g6i7")
        r = engine(new).run(g, **opts)
        self.assertEqual(r, engine(old).run(g, **opts))
        for m in r["lines"][0][1]:
            g.push(m)
        self.assertEqual(xq.exchange(g, "d4e2"), 50)

    def test_limit_horizon(self):
        game = xq.Game("3k5/9/9/9/9/9/9/9/R8/5K3 b - - 118 1")
        old = engine(S46 + [3, 0]).run(game, depth=1, multi=2)
        self.assertTrue(all(s < -1000 for s, _, _ in old["lines"]))
        for depth in (0, 4):
            model = S46 + [11, 0]
            model[0] = depth  # Even a static cutoff must respect forced results.
            e = engine(model)
            report = e.run(game, depth=1, multi=2)
            self.assertEqual({pv[0] for _, pv, _ in report["lines"]}, set(game.legal()))
            for score, pv, exact in report["lines"]:
                self.assertEqual((score, len(pv), exact), (0, 2, True))
                ref = Referee(game.fen())
                for m in pv:
                    ref.push(m)
                self.assertEqual(ref.verdict()[1], "limit")
            self.assertEqual(report["qnodes"], report["nodes"] - 1)
            short = e.run(game, depth=1, force="d9e9", nodes=2)
            self.assertEqual((short["depth"], short["nodes"]), (0, 2))
            self.assertEqual(short["lines"], [(0, ["d9e9"], False)])

    def test_pruned_quiet_reply_can_force_repetition(self):
        # Without move ordering d0c0 comes after d0e0, beyond QuietTail=1.
        # It still has to be searched if it ends the game by repetition,
        # even if the same ply would also reach the quiet limit.
        row = next(r for r in cases() if r["case"] == "6")
        moves = row["moves"].split()
        opts = dict(
            depth=2, force=moves[-2], iterative=False,
            ordering=False, table=False, qsearch=False,
        )
        for clock in (0, 120 - len(moves)):
            game = xq.Game(at(row["position"], clock))
            for move in moves[:-2]:
                game.push(move)
            search = engine(BASE + [0, 0, 1, 0])
            report = search.run(game, **opts)
            self.assertEqual(report["lines"], [(-29998, moves[-2:], True)])
            search.clear()
            fresh = search.run(xq.Game(game.fen()), **opts)
            if clock:
                self.assertEqual(fresh["lines"][0][0], 0)
            else:
                self.assertLess(abs(fresh["lines"][0][0]), 20000)
                self.assertEqual(fresh["nodes"], 3)

    def test_limit_horizon_history_and_exemptions(self):
        # In case 6 Black can force a third occurrence on the very last ply.
        row = next(r for r in cases() if r["case"] == "6")
        ms = row["moves"].split()
        game = xq.Game(at(row["position"], 120 - len(ms)))
        for m in ms[:-2]:
            game.push(m)
        e = engine(S46 + [11, 0])
        opts = dict(depth=1, force=ms[-2])
        self.assertEqual(e.run(game, **opts)["lines"], [(-29998, ms[-2:], True)])
        fresh = xq.Game(game.fen())
        self.assertEqual(e.run(fresh, **opts)["lines"][0][0], 0)
        self.assertEqual(e.run(game, **opts)["lines"][0][0], -29998)

        # An eleventh check need not advance the clock. A legal capture
        # likewise means that the last quiet ply is not forced.
        history = xq.Game(at(LONG, 99))
        for m in CHECKS[:19]:
            history.push(m)
        capture = xq.Game("3k5/9/9/9/9/9/9/r8/R8/5K3 b - - 118 1")
        for g, move in ((history, CHECKS[19]), (capture, "d9e9")):
            opts = dict(depth=1, force=move)
            old = engine(S46 + [3, 0]).run(g, **opts)
            self.assertEqual(engine(S46 + [11, 0]).run(g, **opts), old)
        # Same FEN, but without prior checks a stalemating reply wins on 120.
        result = e.run(xq.Game(history.fen()), depth=1, force=CHECKS[19])
        self.assertEqual(result["lines"][0][0], -29998)
        ref = Referee(history.fen())
        for m in result["lines"][0][1]:
            ref.push(m)
        self.assertEqual(ref.verdict()[1], "stalemate")

    def test_probe_after_evasion(self):
        forced = "9/4k4/R2RN4/9/9/C8/1r7/9/9/3K5 w - - 0 1"
        choice = "9/4k4/RNR1N4/9/9/Cn7/1r7/9/9/3K5 w - - 0 1"
        for fen, move, replies, modes in (
            (forced, "d7d8", {"e8e9"}, (5, 6, 7)),
            (choice, "c7c8", {"e8e9", "e8e7"}, (6, 7)),
        ):
            g = xq.Game(fen)
            g.push(move)
            self.assertEqual(set(g.legal()), replies)
            g.pop()
            opts = dict(depth=1, force=move)
            baseline = engine(S46 + [3, 0]).run(g, **opts)
            self.assertLess(baseline["lines"][0][0], 29000)
            for mode in (5, 6, 7, 8):
                e = engine(S46 + [mode, 0])
                report = e.run(g, **opts)
                if mode not in modes:
                    self.assertEqual(report, baseline)
                    continue
                score, pv, exact = report["lines"][0]
                self.assertEqual((score, len(pv), exact), (29997, 3, True))
                ref = Referee(fen)
                for m in pv:
                    ref.push(m)
                self.assertEqual(ref.verdict()[:2], ("1-0", "checkmate"))
                if fen == forced:
                    self.assertEqual(pv, [move, "e8e9", "a4e4"])
                    self.assertEqual((report["nodes"], report["qnodes"]), (4, 3))
                    short = e.run(g, nodes=3, **opts)
                    self.assertEqual(short["lines"], [(0, [move], False)])
                    self.assertEqual(
                        e.run(xq.Game(at(fen, 117)), **opts)["lines"][0][0], score
                    )
                    self.assertEqual(
                        e.run(xq.Game(at(fen, 118)), **opts)["lines"][0][0], 0
                    )

    def test_capture_exposes_a_quiet_mate(self):
        fen = "4k4/9/2R1N4/9/9/C8/1r7/9/9/3K5 w - - 0 1"
        g = xq.Game(fen)
        opts = dict(depth=1, force="c7b7")
        for mode in (3, 5, 6, 8):
            report = engine(S46 + [mode, 0]).run(g, **opts)
            self.assertEqual(report["lines"][0][1], ["c7b7", "b3b7"])
        # The capture loses immediately, but Black can decline it. The
        # all-node probe should keep stand pat, not claim a forced mate.
        ref = Referee(fen)
        for m in ("c7b7", "b3b7", "a4e4"):
            ref.push(m)
        self.assertEqual(ref.verdict()[:2], ("1-0", "checkmate"))
        v = S46 + [7, 0]
        report = engine(v).run(g, **opts)
        g.push("c7b7")
        self.assertEqual(report["lines"], [(-xq.model_score(g, v), ["c7b7"], True)])

    def test_sparse_stalemate_probe(self):
        fen = "9/R3k4/5R3/9/9/9/4P4/9/9/4K4 b - - 0 1"
        opts = dict(depth=1, force="e8e9")
        for mode in (3, 5, 6, 7):
            r = engine(S46 + [mode, 0]).run(xq.Game(fen), **opts)
            self.assertGreater(r["lines"][0][0], -29000)
        e = engine(S46 + [8, 0])
        for n in (0, 118):
            g = xq.Game(at(fen, n))
            report = e.run(g, **opts)
            score, pv, exact = report["lines"][0]
            self.assertEqual((score, exact), (-29998, True))
            self.assertEqual((report["nodes"], report["qnodes"]), (3, 2))
            ref = Referee(at(fen, n))
            for m in pv:
                ref.push(m)
            self.assertEqual(ref.verdict()[:2], ("1-0", "stalemate"))
            self.assertEqual(e.run(g, nodes=2, **opts)["depth"], 0)
        self.assertEqual(e.run(xq.Game(at(fen, 119)), **opts)["lines"][0][0], 0)

    def test_forced_mate_budget_and_clock(self):
        fen = "5k3/9/5R3/9/9/2B6/4P4/5C3/9/3AKA3 b - - 0 1"
        opts = dict(depth=1, force="f9e9")
        old = engine(S46 + [3, 0]).run(xq.Game(fen), **opts)
        self.assertGreater(old["lines"][0][0], -29000)
        e = engine(S46 + [9, 0])
        for clock in (0, 116):
            e.clear()
            g = xq.Game(at(fen, clock))
            report = e.run(g, **opts)
            pv = ["f9e9", "f2e2", "e9d9", "f7d7"]
            self.assertEqual(report["lines"], [(-29996, pv, True)])
            wide = engine(S46 + [10, 0]).run(xq.Game(at(fen, clock)), **opts)
            self.assertEqual(report, wide)
            self.assertEqual((report["nodes"], report["qnodes"]), (5, 4))
            ref = Referee(at(fen, clock))
            for move in pv:
                ref.push(move)
            self.assertEqual(ref.verdict()[:2], ("1-0", "checkmate"))
            short = e.run(g, nodes=4, **opts)
            self.assertEqual(short["lines"], [(0, ["f9e9"], False)])
            self.assertEqual((short["nodes"], short["depth"]), (4, 0))
        for clock in (117, 118):
            r = e.run(xq.Game(at(fen, clock)), **opts)
            self.assertGreater(r["lines"][0][0], -29000)

    def test_long_probe_window(self):
        from learn.model import O

        v = S46.copy()
        v[O["pvs"]] = 1
        old, full, wide = (
            engine(v + [mode, 0]).run(xq.Game(C), depth=1) for mode in (3, 9, 10)
        )
        self.assertLess(old["qnodes"], wide["qnodes"])
        self.assertLess(wide["qnodes"], full["qnodes"])
        self.assertEqual(old["lines"][0], wide["lines"][0])
        self.assertEqual(full["lines"][0], wide["lines"][0])

    def test_forced_mate_requires_one_evasion(self):
        fen = "9/4k4/2R1N4/9/9/C8/9/1r7/9/3K5 b - - 0 1"
        g = xq.Game(fen)
        e = engine(S46 + [9, 0, 0, 0])
        r = e.run(g, depth=1, force="b2b3")
        self.assertGreater(r["lines"][0][0], -29000)
        g.push("b2b3")
        g.push("c7c8")
        self.assertEqual(set(g.legal()), {"e8e9", "e8e7"})
        g.push("e8e9")
        g.push("a4e4")
        self.assertEqual(g.verdict()[:2], ("1-0", "checkmate"))

    def test_forced_mate_preserves_repetition(self):
        g = xq.Game("4k4/3R5/R3N4/9/9/C8/1r7/9/9/3K5 w - - 0 1")
        cycle = ["d8d7", "e9e8", "d7d8", "e8e9"]
        for m in cycle + cycle[:1]:
            g.push(m)
        e = engine(S46 + [9, 0])
        opts = dict(depth=1, force="e9e8")
        fresh = e.run(xq.Game(g.fen()), **opts)
        self.assertEqual(fresh["lines"], [(-29996, cycle[1:] + ["a4e4"], True)])
        self.assertGreater(e.run(g, **opts)["lines"][0][0], -29000)
        for m in cycle[1:]:
            g.push(m)
        self.assertEqual(g.verdict()[:2], ("1/2-1/2", "repetition"))

    def test_unsuccessful_probe_preserves_capture_search(self):
        original = engine(S46).run(xq.Game(), depth=1)
        for probe in range(1, 9):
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

    def test_v8_bounds_and_reset(self):
        s70 = S46 + [3, 0]
        for suffix in ([-1, 0], [4, 0], [0, -1], [0, 4], [0, 0, 0]):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                engine(s70 + suffix)
        with self.assertRaises(ValueError):
            engine(S46 + [17, 0, 0, 0])
        for model in (s70, s70 + [0, 0], S46, BASE):
            search = engine(s70 + [2, 1])
            search.run(xq.Game(), depth=4)
            search.configure(model)
            ref = engine(s70 if len(model) > len(s70) else model)
            self.assertEqual(
                search.run(xq.Game(), depth=4), ref.run(xq.Game(), depth=4)
            )

    def test_quiet_escape_before_horizon(self):
        from hl.layout import METHODS, SIZE, V4

        # HL600 training game 394. A crossed pawn on g8 attacks f8.
        # Capturing it is tempting, but the rook can also retreat to f3.
        fen = "3ak1b2/4ar3/b1n3P2/2p5p/p8/4p4/P1P1c1N1P/N3B4/4A2R1/2B1KA3 w - - 0 23"
        game = xq.Game(fen)
        parent = list(map(int, Path("models/dev595/s156.txt").read_text().split()))
        opts = dict(depth=2, force="g7g8")
        control = engine(parent).run(game, **opts)
        self.assertEqual(control["lines"], [(-10, ["g7g8", "f8g8", "g3e4"], True)])
        game.push("g7g8")
        self.assertEqual(xq.exchange(game, "f8f3"), 0)
        self.assertEqual(engine(parent).run(game, 4000, 64)["lines"][0][1][0], "f8f3")
        game.pop()
        near = xq.Game(at(fen, 118))
        ref = Referee(near.fen())
        ref.push("g7g8")
        ref.push("f8f3")
        self.assertEqual(ref.verdict()[:2], ("1/2-1/2", "limit"))
        for mode in (2, 3):
            model = parent.copy()
            model[SIZE + 7] = mode
            r = engine(model).run(game, **opts)
            self.assertEqual(r["lines"], [(-161, ["g7g8", "f8f3"], True)])
            self.assertEqual((r["nodes"], r["qnodes"]), (21, 18))
            short = engine(model).run(game, nodes=20, **opts)
            self.assertEqual((short["depth"], short["lines"]), (1, control["lines"]))
            self.assertEqual(
                engine(model).run(near, **opts), engine(parent).run(near, **opts)
            )
            for extra in (dict(ordering=False), dict(prune=False)):
                self.assertEqual(
                    engine(model).run(game, **opts, **extra),
                    engine(parent).run(game, **opts, **extra),
                )
            plain = parent.copy()
            plain[V4 + METHODS.index("escape")] = 0
            model[V4 + METHODS.index("escape")] = 0
            self.assertEqual(
                engine(model).run(game, **opts), engine(plain).run(game, **opts)
            )

    def test_second_quiet_escape(self):
        from hl.layout import SIZE

        # HL600 training game 50. The same rook already has a searched
        # quiet escape to e4. Only mode 3 may restore another one.
        g = xq.Game(
            "3nkabr1/4aR3/4b3n/2p1p1p1p/p2N5/2P6/P3r1c1P/B3C3B/5R3/3AKA3 w - - 0 17"
        )
        parent = list(map(int, Path("models/dev595/s156.txt").read_text().split()))
        opts = dict(depth=2, force="e2e1")
        control = engine(parent).run(g, **opts)
        self.assertEqual(control["lines"], [(-224, ["e2e1", "e3e4"], True)])
        parent[SIZE + 7] = 2
        self.assertEqual(engine(parent).run(g, **opts), control)
        parent[SIZE + 7] = 3
        result = engine(parent).run(g, **opts)
        self.assertEqual(result["lines"], [(-377, ["e2e1", "e3e2"], True)])
        self.assertEqual((result["nodes"], result["qnodes"]), (111, 108))

    def test_capture_reduction_scope(self):
        s70 = S46 + [3, 0]

        def search(mode, **opts):
            return engine(s70 + [mode, 0]).run(xq.Game(), **opts)

        for opts in (
            dict(depth=2),
            dict(depth=3, multi=3),
            dict(depth=3, ordering=False),
            dict(depth=2, prune=False, qsearch=False),
        ):
            for mode in (1, 2, 3):
                self.assertEqual(search(0, **opts), search(mode, **opts))
        interior = search(1, depth=3)
        root = search(2, depth=3)
        self.assertEqual(interior["lines"][0], search(0, depth=3)["lines"][0])
        self.assertLess(root["nodes"], interior["nodes"])
        self.assertEqual(root["lines"][0], interior["lines"][0])
        self.assertFalse(any(exact for _, _, exact in root["lines"][1:]))

    def test_quiet_count_and_terminal_history(self):
        from hl.layout import METHODS, V4

        v = S46 + [3, 0]

        def search(count):
            return engine(v + [0, count]).run(xq.Game(C), depth=2)

        self.assertGreater(search(1)["nodes"], search(0)["nodes"])
        v[V4 + METHODS.index("lmp")] = 0
        v[-4] = 0  # QuietTail
        self.assertEqual(search(1), search(0))
        trial = engine(S46 + [3, 0, 2, 1])
        for n, score in ((118, -29998), (119, 0)):
            r = trial.run(xq.Game(at(C, n)), depth=1, force="b3b7")
            self.assertEqual(r["lines"][0][0], score)
        for n in (119, 120):
            r = trial.run(xq.Game(at(xq.START, n)), depth=4, multi=128)
            self.assertEqual(r["lines"][0][0], 0)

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
