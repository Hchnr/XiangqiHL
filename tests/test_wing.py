"""Directional bonuses for attackers opposite a missing advisor or elephant."""

import random
import unittest
from importlib.util import find_spec

import xq_native as xq

from arena.referee import State
from hl.layout import EXTRA, SIZE, SOURCE
from learn.model import O, engine
from tests.vectors import PERFT
from tune.recipes import S156, read

PARENT = read("models/dev595/s156.txt", S156, SIZE + 8 + 588 + 225 + 1)
V14 = PARENT + [0] * 252
LEFT = "3ak4/9/9/2R6/9/4P4/9/9/9/4K4"
RIGHT = "3ak4/9/9/6R2/9/4P4/9/9/9/4K4"


def reference(fen):
    # Compare the defender on the far side of the palace to the one on
    # the attacker's side. The referee numbers squares from Red's left.
    board = State.parse(fen).board
    result = [0] * 16
    for i, p in enumerate(board):
        if not p or p.upper() not in "RNCP":
            continue
        rank, file = divmod(i, 9)
        advance = rank if p.isupper() else 9 - rank
        if advance < 5 or file == 4:
            continue
        home, sign = (81, 1) if p.isupper() else (0, -1)
        slot = 2 * "RNCP".index(p.upper()) + (advance >= 7)
        for offset, guard, left in ((0, "a", 3), (8, "b", 2)):
            defender = guard if p.isupper() else guard.upper()
            near = left if file < 4 else 8 - left
            far = 8 - near
            result[offset + slot] += sign * (
                (board[home + far] == defender) - (board[home + near] == defender)
            )
    return result


def examples():
    # One positive contribution for each of the 16 slots, in order.
    for back in ("3ak4", "2b1k4"):
        for piece in "RNCP":
            for y in (5, 7):
                rows = [back] + ["9"] * 8 + ["5K3"]
                rows[9 - y] = f"6{piece}2"
                yield "/".join(rows) + " w"


def positions():
    yield from examples()
    rng = random.Random(10735)
    for fen in (*PERFT, RIGHT + " w"):
        g = xq.Game(fen)
        for _ in range(40):
            yield g.fen()
            if g.verdict()[0] != "*":
                break
            g.push(rng.choice(g.legal()))


class Wing(unittest.TestCase):
    def test_rook_and_back_rank(self):
        for board, move, direction in ((LEFT, "c6c9", -1), (RIGHT, "g6g9", 1)):
            g = xq.Game(board + " w")
            self.assertEqual(xq.model_score(g, PARENT), 1241)
            trial = V14 + [37] + [0] * 15
            self.assertEqual(xq.model_score(g, trial), 1241 + direction * 37)
            g.push(move)
            self.assertEqual(State.parse(g.fen()).check, direction == 1)

    def test_slots_and_exclusions(self):
        table = list(range(1, 17))
        for i, fen in enumerate(examples()):
            self.assertEqual(reference(fen), [int(k == i) for k in range(16)])
            g = xq.Game(fen)
            self.assertEqual(xq.model_score(g, V14 + table), xq.model_score(g, V14) + i + 1)
        for board in (
            "2NCk4/9/9/6R2/9/9/9/9/9/5K3",  # Invaders on the guard squares.
            "2nrk4/9/9/6R2/9/9/9/9/9/5K3",  # Defenders of the wrong type.
            "2bakab2/9/9/6R2/9/9/9/9/9/5K3",  # Both wings intact.
            "2bak4/9/9/9/4P4/9/9/9/9/5K3",  # Central file.
            "2bak4/9/9/9/9/6P2/9/9/9/5K3",  # Still on the home side.
        ):
            g = xq.Game(board + " w")
            self.assertEqual(xq.model_score(g, V14 + table), xq.model_score(g, V14))

    def test_random_scores_and_symmetry(self):
        rng = random.Random(31991)
        flat = V14.copy()
        flat[EXTRA:SOURCE] = [0] * (SOURCE - EXTRA)
        flat[O["mobility"]] = 0
        for fen in positions():
            board, turn, *_ = fen.split()
            rows = board.split("/")
            mirror = "/".join(row[::-1] for row in rows) + " " + turn
            flipped = "/".join(rows[::-1]).swapcase() + (" b" if turn == "w" else " w")
            table = [rng.randint(-200, 200) for _ in range(16)]
            dot = sum(x * w for x, w in zip(reference(fen), table, strict=True))
            g = xq.Game(fen)
            for model in (V14, flat):
                want = xq.model_score(g, model) + (dot if turn == "w" else -dot)
                trial = model + table
                self.assertEqual(xq.model_score(g, trial), want)
                self.assertEqual(xq.model_score(xq.Game(mirror), trial), want)
                self.assertEqual(xq.model_score(xq.Game(flipped), trial), want)

    def test_wing_reverses_lead_before_scale(self):
        scale, phase = [0] * 75, [0] * 175
        phase[7 * (5 * 2)] = 31  # Red rook, no black attacking pieces.
        scale[3 * 2] = -128  # Halve the score only if Black is ahead.
        model = PARENT + scale + phase + [2, 1] + [-2000] + [0] * 15
        for turn, sign in (("w", 1), ("b", -1)):
            g = xq.Game(RIGHT + " " + turn)
            self.assertEqual(xq.model_score(g, model), -364 * sign)

    def test_bounds_and_scout_compatibility(self):
        live = V14 + [2000, -2000] * 8
        for v in (live[:-1], live + [0, 0, 0], V14 + [-2001] + [0] * 15, live[:-1] + [2001]):
            with self.assertRaises(ValueError):
                engine(v)
        for bad in ([-1, 0], [4, 0], [0, -1], [0, 3]):
            with self.assertRaises(ValueError):
                engine(V14[:-2] + bad + [0] * 16)
        g = xq.Game()
        trial = engine(live)
        # Zero tempo and continuation leave all v15 terms intact.
        self.assertEqual(engine(live + [0, 0]).run(g, depth=4), trial.run(g, depth=4))
        for model in (PARENT, V14, V14[:-2] + [2, 0], V14[:-2] + [0, 2]):
            expected = engine(model).run(g, depth=4)
            padded = model + [0] * (len(live) - len(model))
            self.assertEqual(engine(padded).run(g, depth=4), expected)
            trial.configure(live)
            trial.run(xq.Game(RIGHT + " w"), 1024, 5)
            trial.configure(model)
            self.assertEqual(trial.run(g, depth=4), expected)

    @unittest.skipUnless(find_spec("numpy"), "requires NumPy")
    def test_training_features(self):
        import numpy as np
        from tune.wing import features, measure

        fens = list(positions())
        rows = np.array([measure(xq.Game(fen))[2:] for fen in fens])
        x = features(rows)
        self.assertEqual(x.shape, (len(fens), 16))
        np.testing.assert_array_equal(x, [reference(fen) for fen in fens])
