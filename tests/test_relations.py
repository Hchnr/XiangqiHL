import unittest
import random
from arena.referee import State
from tests.vectors import PERFT
import xq_native as xq
from hl.layout import EXTRA, SIZE, initial, V4
from hl.samples import BASE
from learn.model import engine


class Relations(unittest.TestCase):
    def test_piece_square_indices(self):
        # Derive bins directly from FEN, independently of C++ rank masks.
        rng = random.Random(38591)
        phases = set()
        for fen in PERFT:
            g = xq.Game(fen)
            for _ in range(64):
                expected = [0] * 350
                major = 0
                for square, piece in enumerate(State.parse(g.fen()).board):
                    if not piece:
                        continue
                    kind = "RNCPABK".index(piece.upper())
                    rank, file = divmod(square, 9)
                    if piece.islower():
                        rank = 9 - rank
                    idx = 50 * kind + 5 * rank + min(file, 8 - file)
                    expected[idx] += 1 if piece.isupper() else -1
                    major += 2 if kind == 0 else int(kind <= 2)
                phases.add(major <= 8)
                self.assertEqual(xq.features(g)[:350], expected)
                self.assertEqual(
                    xq.relations(g)[:350], expected if major <= 8 else [0] * 350
                )
                if g.verdict()[0] != "*":
                    break
                g.push(rng.choice(g.legal()))
        self.assertEqual(phases, {False, True})

    def test_material_counts(self):
        # Evaluate the imbalance terms one piece at a time, independently
        # of the engine's aggregated red/black cross-products.
        rng = random.Random(72109)
        for fen in PERFT:
            g = xq.Game(fen)
            for _ in range(100):
                board = g.fen().split()[0]
                expected = [0] * 49
                for side, sign in (("RNCPABK", 1), ("rncpabk", -1)):
                    for c in board:
                        if c not in side:
                            continue
                        start = 7 * side.index(c)
                        for j, other in enumerate(side.swapcase()[:6]):
                            expected[start + j] += sign * board.count(other)
                        if board.count(c) > 1:
                            expected[start + 6] += sign
                self.assertEqual(xq.relations(g)[350:399], expected)
                if g.verdict()[0] != "*":
                    break
                g.push(rng.choice(g.legal()))

    def test_identity(self):
        for fen in PERFT:
            g = xq.Game(fen)
            self.assertEqual(
                engine(initial()).run(g, 2000, 64), engine(BASE).run(g, 2000, 64)
            )
        for idx in range(V4, EXTRA):
            v = initial()
            v[idx] = 2
            with self.assertRaises(ValueError):
                engine(v)

    def test_signed_terms(self):
        rng = random.Random(12921)
        for lo, hi in [
            (0, 350),
            (350, 399),
            (399, 497),
            (497, 546),
            (546, 588),
            (588, 640),
            (0, 640),
        ]:
            weights = [rng.randint(-20, 20) if lo <= i < hi else 0 for i in range(640)]
            v = initial()
            v[EXTRA : EXTRA + 640] = weights
            self.assertEqual(len(v), SIZE)
            for fen in PERFT:
                g = xq.Game(fen)
                for _ in range(50):
                    b, turn, *_ = g.fen().split()
                    flipped = xq.Game(
                        b[::-1].swapcase() + (" b" if turn == "w" else " w")
                    )
                    self.assertEqual(
                        xq.relations(g), [-i for i in xq.relations(flipped)]
                    )
                    mirror = xq.Game(
                        "/".join(r[::-1] for r in b.split("/")) + " " + turn
                    )
                    self.assertEqual(xq.relations(g), xq.relations(mirror))
                    dot = sum(
                        x * y for x, y in zip(xq.relations(g), weights, strict=True)
                    )
                    self.assertEqual(
                        xq.model_score(g, v),
                        xq.model_score(g, BASE) + (1 if turn == "w" else -1) * dot,
                    )
                    if g.verdict()[0] != "*":
                        break
                    g.push(rng.choice(g.legal()))
