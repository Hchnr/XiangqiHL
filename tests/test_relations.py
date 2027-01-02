import unittest
import random
from importlib.util import find_spec
from arena.referee import State
from tests.vectors import PERFT
import xq_native as xq
from hl.layout import EXTRA, SIZE, initial, V4
from hl.samples import BASE
from learn.model import O, engine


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

    def test_distance_to_opposing_general(self):
        # Independent of the evaluation tables and of side to move.
        rng = random.Random(86891)
        for fen in PERFT:
            g = xq.Game(fen)
            for _ in range(64):
                board = State.parse(g.fen()).board
                proximity, buckets, near = [0] * 4, [0] * 49, [0] * 4
                for i, piece in enumerate(board):
                    if not piece:
                        continue
                    kind = "RNCPABK".index(piece.upper())
                    sign = 1 if piece.isupper() else -1
                    rank, file = divmod(i, 9)
                    r, f = divmod(board.index("k" if sign > 0 else "K"), 9)
                    dx, dy = abs(file - f), abs(rank - r)
                    distance = dx + dy
                    buckets[7 * kind + min(6, distance)] += sign
                    if kind < 4 and dx <= 1 and dy <= 2:
                        near[kind] += sign
                    if kind < 3:
                        proximity[kind] += sign * max(0, 7 - distance)
                    elif kind == 3 and (rank >= 5) == (sign > 0):
                        proximity[kind] += sign * max(0, 5 - distance)
                self.assertEqual(xq.features(g)[357:361], proximity)
                relations = xq.relations(g)
                self.assertEqual(relations[497:546], buckets)
                self.assertEqual(relations[595:599], near)
                if g.verdict()[0] != "*":
                    break
                g.push(rng.choice(g.legal()))

    def test_control_counts(self):
        # Geometric reach includes pinned pieces and friendly destinations.
        from arena.referee import reachable

        rng = random.Random(21975)
        costs = dict(zip("RNCPABK", [9, 4, 5, 1, 2, 2, 20]))
        for fen in PERFT:
            g = xq.Game(fen)
            for _ in range(32):
                expected = [0] * 42
                board = State.parse(g.fen()).board
                pieces = [(i, p) for i, p in enumerate(board) if p]
                for dst, piece in pieces:
                    attackers = [p for src, p in pieces if reachable(board, src, dst)]
                    side = piece.isupper()
                    enemy = [p.upper() for p in attackers if p.isupper() != side]
                    own, opp = len(attackers) - len(enemy), len(enemy)
                    target = piece.upper()
                    flags = (
                        own > 0,
                        not own and opp > 0,
                        opp > own,
                        any(costs[p] < costs[target] for p in enemy),
                        own >= 2,
                        opp >= 2,
                    )
                    for row, flag in enumerate(flags):
                        if flag:
                            i = row * 7 + "RNCPABK".index(target)
                            expected[i] += 1 if side else -1
                self.assertEqual(xq.relations(g)[546:588], expected)
                if g.verdict()[0] != "*":
                    break
                g.push(rng.choice(g.legal()))

    def test_folded_control_weights(self):
        # The red rook on e5 has two defenders and three attackers in the
        # first case. Removing the black pawn ties the counts at two each.
        for ranks, flags in (
            ("4p4/3PRP3/2n3n2", [1, 0, 1, 1, 1, 1]),
            ("9/3PRP3/2n3n2", [1, 0, 0, 1, 1, 1]),
            ("4p4/4R4/2n3n2", [0, 1, 1, 1, 0, 1]),
            ("9/3PRP3/9", [1, 0, 0, 0, 1, 0]),
        ):
            for turn, sign in (("w", 1), ("b", -1)):
                g = xq.Game(f"5k3/9/9/{ranks}/9/9/9/3K5 {turn}")
                self.assertEqual(xq.relations(g)[546:588:7], flags)
                v = [0] * SIZE
                v[O["late"]] = 1
                for weights in ([2000] * 6, [-2000] * 6, [1, -2, 4, -8, 16, -32]):
                    v[EXTRA + 546 : EXTRA + 588 : 7] = weights
                    dot = sum(x * y for x, y in zip(flags, weights, strict=True))
                    self.assertEqual(xq.model_score(g, v), sign * dot)

    def test_control_with_mobility_options(self):
        # Raw relations always trace control independently of the base terms.
        rng = random.Random(91583)
        weights = [rng.randint(-20, 20) for _ in range(640)]
        v = initial()
        v[EXTRA : EXTRA + 640] = weights
        for fen in PERFT:
            g = xq.Game(fen)
            for _ in range(32):
                dot = sum(x * y for x, y in zip(xq.relations(g), weights, strict=True))
                sign = 1 if g.fen().split()[1] == "w" else -1
                for mobility, tactical in [(0, 1), (1, 0), (1, 1)]:
                    v[O["mobility"]], v[O["tactical"]] = mobility, tactical
                    self.assertEqual(
                        xq.model_score(g, v),
                        xq.model_score(g, v[:V4]) + sign * dot,
                    )
                if g.verdict()[0] != "*":
                    break
                g.push(rng.choice(g.legal()))

    def test_tactical_control_weights(self):
        from hl.layout import PRIOR, W

        # Isolate the five tactical features and cancel each one with the
        # corresponding signed relations. Keep the raw feature paths separate.
        bonuses = [101, -211, 307, -401, 503]
        base = initial()
        base[W:PRIOR] = [0] * 372 + bonuses
        other, counts, cancel = base.copy(), base.copy(), base.copy()
        other[EXTRA + 392] = 17  # Nonzero relations without control.
        counts[EXTRA + 546] = 23  # Control without any attack-pair weights.
        for t in range(3):
            own = EXTRA + 399 + 7 * t
            enemy = EXTRA + 448 + 7 * t
            cancel[own : own + 3] = [-bonuses[0]] * 3
            cancel[enemy : enemy + 3] = [-x for x in bonuses[1:4]]
            cancel[enemy + 6] = -bonuses[4]

        for fen, feature in (
            ("3k5/9/9/9/4N4/4R4/9/9/9/5K3 w", 0),
            ("3k5/9/9/9/4r4/2N6/9/9/9/5K3 w", 1),
            ("3k5/9/9/4n4/4P4/4C4/9/9/9/5K3 w", 2),
            ("3k5/9/9/9/4c4/4R4/9/9/9/5K3 w", 3),
            ("3k5/9/3R5/9/9/9/9/9/9/5K3 b", 4),
        ):
            g = xq.Game(fen)
            sign = 1 if fen.endswith(" w") else -1
            self.assertEqual(
                xq.features(g)[372:], [int(i == feature) for i in range(5)]
            )
            raw = xq.relations(g)
            for v in (base[:V4], base, other, counts, cancel):
                extra = sum(w * x for w, x in zip(v[EXTRA:], raw))
                if v is cancel:
                    self.assertEqual(extra, -bonuses[feature])
                for mobility, tactical in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    v[O["mobility"]], v[O["tactical"]] = mobility, tactical
                    bonus = bonuses[feature] if mobility and tactical else 0
                    self.assertEqual(xq.model_score(g, v), sign * (bonus + extra))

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

    def test_folded_material_weights(self):
        from dataclasses import replace

        # Remove one red type at a time. Every off-diagonal product in
        # its row is nonzero, as are its partner and general terms.
        start = State.parse(xq.START)
        for t, piece in enumerate("RNCPAB"):
            board = tuple("" if p == piece else p for p in start.board)
            sign = 1 if t % 2 == 0 else -1
            g = xq.Game(replace(start, board=board, red=sign > 0).fen())
            raw = xq.relations(g)[350:399]
            count = start.board.count(piece)
            self.assertEqual(raw[42 + t], count)
            self.assertEqual(raw[7 * t + 6], -count)
            self.assertEqual(raw[7 * t + t], 0)
            tables = [{7 * t + t: 2000}, {42 + t: 127}, {7 * t + 6: -97}]
            for a in range(t):
                lo, hi = 7 * t + a, 7 * a + t
                self.assertEqual(raw[lo], -count * start.board.count("RNCPAB"[a]))
                self.assertEqual(raw[hi], -raw[lo])
                tables.extend(
                    [{lo: 31}, {hi: 37}, {lo: 71, hi: 71}, {lo: -2000, hi: 2000}]
                )

            v = initial()
            for mobility in (0, 1):
                v[O["mobility"]] = mobility
                base = xq.model_score(g, v[:V4])
                for table in tables:
                    weights = [table.get(i, 0) for i in range(49)]
                    v[EXTRA + 350 : EXTRA + 399] = weights
                    dot = sum(x * w for x, w in zip(raw, weights, strict=True))
                    expected = min(27000, max(-27000, base + sign * dot))
                    self.assertEqual(xq.model_score(g, v), expected, (piece, table))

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


@unittest.skipUnless(find_spec("numpy"), "relation fits require NumPy")
class RelationFits(unittest.TestCase):
    def test_feature_groups(self):
        from hl.layout import PRIOR, SOURCE, W
        from tune.relations import COMBINED, MATERIAL, PARTNERS, PROFILES

        self.assertEqual(
            {k: len(v) for k, v in PROFILES.items()},
            dict(partners=47, pressure=375, combined=525, palace=303, tactical=245),
        )
        offset = PRIOR - W
        self.assertEqual(
            PARTNERS,
            {368, 369} | {offset + i for i in [*range(350, 392), 629, 630, 631]},
        )
        self.assertTrue(all(group <= COMBINED for group in PROFILES.values()))
        self.assertTrue(
            COMBINED.isdisjoint(MATERIAL | set(range(offset + 392, offset + 399)))
        )
        self.assertEqual(max(COMBINED), offset + SOURCE - EXTRA - 1)

    def test_fit_preserves_material_and_excludes_held_games(self):
        from unittest.mock import patch

        import numpy as np

        from hl.layout import PRIOR, SOURCE, W
        from tune.relations import fit

        m = np.zeros((5, 11), dtype=int)
        m[:, 0], m[:, 4] = [0, 1, 1, 8, 2], 1
        x = np.zeros((len(m), PRIOR - W + SOURCE - EXTRA))
        x[:, [200, 350, 368, PRIOR - W + 350, -1]] = 1
        batch = (0, m, x, np.zeros(len(m)), np.array([True] * 4 + [False]))
        with patch("tune.relations.leaf_batches", return_value=[batch]):
            first = list(fit(initial(), []))
            m[[0, 3], 4] = -1
            second = list(fit(initial(), []))
        for (name, v, stats), (_, other, repeat) in zip(first, second, strict=True):
            self.assertEqual((stats["train"], stats["held"]), (2, 2))
            self.assertEqual(v, other)
            self.assertNotEqual(stats["wdl_mse"], repeat["wdl_mse"])
            changed = {i for i, (a, b) in enumerate(zip(v, initial())) if a != b}
            expected = {W + 368, EXTRA + 350} if name != "palace" else set()
            if name in ("palace", "pressure", "combined"):
                expected.add(W + 200)
            if name in ("pressure", "combined", "tactical"):
                expected.add(SOURCE - 1)
            self.assertEqual(changed, expected)
