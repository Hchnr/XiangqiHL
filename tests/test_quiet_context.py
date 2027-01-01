"""Compare the native quiet-move features with the independent geometry."""

import random
import unittest
from pathlib import Path

import xq_native as xq
from arena.referee import Referee, SQUARE, decode, reachable
from hl.layout import SIZE
from learn.model import O, engine
from tests.vectors import PERFT


def reference(state, move):
    src, dst = decode(move)
    piece = state.board[src]
    kind = "RNCPABK".index(piece.upper())
    tier = dict(R=5, N=3, C=4, P=1, A=2, B=2, K=6)

    def targets(board, test):
        friends, enemies = [], []
        for i, c in enumerate(board):
            if c and test(i):
                group = friends if c.isupper() == piece.isupper() else enemies
                group.append(tier[c.upper()])
        return friends, enemies

    def safety(square):
        # Test capture geometry on the destination. On an empty square
        # reachable() would instead generate a cannon's quiet moves.
        board = list(state.board)
        board[square] = piece
        own, enemy = targets(
            board, lambda i: i not in (src, square) and reachable(board, i, square)
        )
        return kind * 14 + 2 * min(enemy, default=0) + bool(own)

    board = state.play(move).board
    own, enemy = targets(board, lambda i: i != dst and reachable(board, dst, i))
    a, b = (sorted(enemy, reverse=True) + [0, 0])[:2]
    return (
        safety(src),
        98 + safety(dst),
        196 + 49 * kind + 7 * a + b,
        539 + 7 * kind + max(own, default=0),
    )


class QuietContext(unittest.TestCase):
    def test_against_independent_referee(self):
        rng = random.Random(295847)
        movers, seen = set(), set()
        for fen in PERFT:
            g, r = xq.Game(fen), Referee(fen)
            for _ in range(48):
                legal = r.legal()
                if r.verdict(legal)[0] != "*":
                    break
                state = r.state
                quiet = [m for m in legal if not state.board[SQUARE[m[2:]]]]
                expected = {m: reference(state, m) for m in quiet}
                self.assertEqual(xq.quiet_context(g), expected)
                movers.update(state.board[SQUARE[m[:2]]].upper() for m in quiet)
                seen.update(a[2] % 7 > 0 for a in expected.values())
                move = rng.choice(legal)
                r.push(move)
                g.push(move)
        self.assertEqual(movers, set("RNCPABK"))
        self.assertEqual(seen, {True, False})

    def test_contacts_through_vacated_square(self):
        # The old square cannot protect its mover or serve as a cannon
        # screen. Two enemy rooks must populate both attack slots.
        for fen, move, expected in (
            ("4k4/9/9/9/r1R5r/9/9/5C3/9/3K5 w", "c5f5", (236, 543)),
            ("4k4/9/9/9/rNC3p1n/9/5p3/5R3/9/3K5 w", "c5f5", (332, 558)),
            ("4k4/9/9/9/9/9/9/C8/N8/r1BK5 w", "a2a6", (329, 553)),
            ("4k4/9/9/9/9/7p1/6N2/9/9/3K5 b", "h4g4", (364, 560)),
        ):
            with self.subTest(move=move, fen=fen):
                result = xq.quiet_context(xq.Game(fen))[move]
                self.assertEqual(result, reference(Referee(fen).state, move))
                self.assertEqual(result[2:], expected)

    def test_weight_layout_and_activation(self):
        # With a flat evaluation the order of tied root scores is stable.
        game = xq.Game()
        base = [0] * (SIZE + 8)
        base[O["late"]] = 1
        ctx = xq.quiet_context(game)
        self.assertEqual(xq.CONTEXT_BINS, 588)
        quiet = [m for m in game.legal() if m in ctx]
        for col in range(4):
            key = next(ctx[m][col] for m in quiet if ctx[m][col] != ctx[quiet[0]][col])
            v = base + [0] * xq.CONTEXT_BINS
            v[len(base) + key] = 700
            r = engine(v).run(game, depth=1, prune=False, qsearch=False)
            actual = [pv[0] for _, pv, _ in r["lines"] if pv[0] in ctx]
            self.assertEqual(actual, sorted(quiet, key=lambda m: ctx[m][col] != key))

    def test_bounds_zero_padding_and_reset(self):
        s70 = list(map(int, Path("models/dev595/s70.txt").read_text().split()))
        base = s70 + [0, 0]
        empty = base + [0] * xq.CONTEXT_BINS
        for v in (empty[:-1], empty + [0], empty[:-1] + [2001]):
            with self.assertRaises(ValueError):
                engine(v)
        search = engine(base + [500] * xq.CONTEXT_BINS)
        for v in (empty, s70):
            search.configure(v)
            ref = engine(s70)
            for fen in PERFT:
                g = xq.Game(fen)
                self.assertEqual(search.run(g, nodes=4000), ref.run(g, nodes=4000))
