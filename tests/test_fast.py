import random
import unittest
import xq_native as xq
from arena.referee import Referee, State, decode
from tests.test_rules import CHECKS, LONG
from tests.vectors import B, PERFT


class FastPath(unittest.TestCase):
    def test_discovered_checks_and_evasions(self):
        double_screen = "4k4/9/4P4/4P4/9/4C4/9/9/9/3K5 w"
        for fen, move in (
            ("4k4/9/9/3P5/9/4C4/9/9/9/3K5 w", "d6e6"),  # supply a screen
            (double_screen, "e7d7"),  # remove the first blocker
            (double_screen, "e6d6"),  # remove the second
            ("4k4/2NR5/9/9/9/9/9/9/9/3K5 w", "d8d4"),  # free a horse's leg
            (B, "a4e4"),  # only a rook interposition saves the general
        ):
            with self.subTest(move=move):
                g, ref = xq.Game(fen), Referee(fen)
                # verify_undo compares the ordered forcing list to all legal
                # moves filtered by the complete check after making each move.
                self.assertEqual(g.verify_undo(), len(ref.legal()))
                g.push(move)
                ref.push(move)
                self.assertTrue(ref.state.check and g.state()[3])
                self.assertCountEqual(g.legal(), ref.legal())
                self.assertTrue(g.captures()[2])
                if fen == B:
                    self.assertEqual(ref.legal(), ["b6e6"])

    def test_evasion_filters(self):
        for fen, allowed, forbidden in (
            # Block a horse's leg, take the horse, or escape double check.
            ("3k5/9/9/9/9/9/9/3n5/R8/4K4 w", "a1d1", "a1e1"),
            ("3k5/9/9/9/9/9/9/R2n5/9/4K4 w", "a2d2", "a2c2"),
            ("3k5/9/9/9/4r4/9/9/3n5/R8/4K4 w", "e0f0", "a1d1"),
            ("3k5/9/9/9/9/9/9/3n1n3/R8/4K4 w", "e0f0", "a1f1"),
            # Block both rook and cannon. Capturing the rook leaves a screen.
            ("3k5/9/9/4c4/9/9/R3r4/R8/9/4K4 w", "a2e2", "a3e3"),
            # Withdraw a screen, add another, or merely replace it.
            ("3k5/9/9/4c4/9/9/4R4/9/9/4K4 w", "e3a3", "e3e4"),
            ("3k5/9/9/4c4/9/9/R3p4/R8/9/4K4 w", "a2e2", "a3e3"),
            ("3k5/9/9/9/9/9/9/9/9/c1R1K4 w", "c0c1", "c0d0"),
            # A pinned cannon, a pinned horse leg and a general capture.
            ("4k4/9/9/9/9/9/4C4/9/9/4K4 w", "e3e4", "e3a3"),
            ("3k5/9/9/9/9/9/9/3n5/3R5/4K4 w", "d1d2", "d1a1"),
            ("3k5/9/9/9/9/9/9/9/4r4/4K4 w", "e0e1", "e0d0"),
            ("3k5/9/9/9/9/9/9/9/9/R2pK4 w", "a0d0", "e0d0"),
        ):
            with self.subTest(fen=fen):
                legal = Referee(fen).legal()
                self.assertIn(allowed, legal)
                self.assertNotIn(forbidden, legal)
                self.assertCountEqual(xq.Game(fen).legal(), legal)
                # Swap sides to exercise the opposite palace and pawn direction.
                board = "/".join(fen.split()[0].swapcase().split("/")[::-1])
                other = board + " b"
                self.assertCountEqual(xq.Game(other).legal(), Referee(other).legal())

    def test_general_exposure(self):
        cases = [
            # Supplying a cannon screen, removing one of two screens.
            ("3k5/9/9/4c4/9/9/R8/9/9/4K4 w", "a3e3"),
            ("3k5/9/9/4c4/9/4P4/n3R4/9/9/4K4 w", "e3a3"),
            # Uncovering the flying general or freeing the horse's leg.
            ("4k4/9/9/9/9/9/nR2C4/9/9/4K4 w", "e3a3"),
            ("5k3/9/9/9/9/3n5/9/9/2nR5/4K4 w", "d1d4"),
            # Capturing elsewhere in check and moving while checkmated.
            ("3k5/9/9/4r4/p8/9/R8/9/9/4K4 w", "a3a5"),
            ("3k5/9/9/9/9/9/R8/9/3rpr3/4K4 w", "a3b3"),
        ]
        for fen, illegal in cases:
            with self.subTest(fen=fen):
                g = xq.Game(fen)
                ref = Referee(fen)
                legal = ref.legal()
                self.assertNotIn(illegal, legal)
                self.assertCountEqual(g.legal(), legal)
                captures, witness, exists, *_ = g.captures()
                self.assertCountEqual(
                    captures, [m for m in legal if ref.state.board[decode(m)[1]]]
                )
                self.assertEqual((witness, exists), (bool(legal),) * 2)

    def test_history_growth_and_divergence(self):
        game = xq.Game(LONG)
        states = []
        for move in CHECKS[:21]:
            states.append((game.state(), game.captures(), game.verdict()))
            game.push(move)
        self.assertTrue(game.state()[-1])
        # Both replies start at the exempt check. Only the capture resets all
        # counters. Reusing the same vector capacity must not leak either line.
        start = game.state()
        for reply in (CHECKS[21], "e7e8", CHECKS[21]):
            game.push(reply)
            ref = Referee(LONG)
            for move in CHECKS[:21] + [reply]:
                ref.push(move)
            self.assertEqual(game.fen(), ref.state.fen())
            self.assertEqual(game.state()[4:], (list(ref.state.checks), ref.state.skip))
            self.assertEqual(game.pop(), reply)
            self.assertEqual(game.state(), start)
        for move, expected in zip(reversed(CHECKS[:21]), reversed(states), strict=True):
            self.assertEqual(game.pop(), move)
            self.assertEqual((game.state(), game.captures(), game.verdict()), expected)

    def test_only_movable_piece_on_each_rank(self):
        # Start from stalemate. Only the added horse can move, even when
        # placed on the last rank probed. Rotate to cover both sides.
        rows = "4k4/3R5/5R3/9/9/9/4P4/9/9/4K4".split("/")
        for rank, row in enumerate(rows):
            board = rows.copy()
            board[rank] = "n" + str(int(row[0]) - 1) + row[1:]
            fen = "/".join(board)
            for layout, side in ((fen, "b"), (fen[::-1].swapcase(), "w")):
                pos = f"{layout} {side} - - 0 1"
                with self.subTest(pos=pos):
                    game = xq.Game(pos)
                    legal = Referee(pos).legal()
                    file = "a" if side == "b" else "i"
                    self.assertEqual({m[0] for m in legal}, {file})
                    self.assertCountEqual(game.legal(), legal)
                    self.assertEqual(game.captures()[1:3], (True, True))

    def test_move_witness(self):
        rng = random.Random(72108)
        for start in PERFT:
            for _ in range(8):
                g = xq.Game(start)
                for _ in range(80):
                    caps, any_move, exists, pieces, attackers, signature = g.captures()
                    legal = g.legal()
                    # Ordering ties in search depend on scanning a0 through i9.
                    sources = [decode(m)[0] for m in legal]
                    self.assertEqual(sources, sorted(sources))
                    board = State.parse(g.fen()).board
                    self.assertEqual(caps, [m for m in legal if board[decode(m)[1]]])
                    self.assertEqual([any_move, exists], [bool(legal)] * 2)
                    self.assertEqual(pieces, sum(bool(x) for x in board))
                    self.assertEqual(
                        attackers, sum(x in set("RNCPrncp") for x in board)
                    )
                    self.assertEqual(signature, xq.Game(g.fen()).captures()[-1])
                    if g.verdict()[0] != "*":
                        break
                    g.push(rng.choice(legal))
