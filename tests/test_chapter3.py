"""Audit an external engine's optional result separately from its legal moves."""

import unittest

import pyffish
from xq_native import Game

from arena.referee import Referee
from tests.vectors import cases, from_ff, to_ff

# Case -> pyffish score as seen by Red. Each discrepancy is documented in rules/README.md.
FF_DIFFERENCES = {
    8: 0,
    18: 0,
    22: 0,
    25: 1,
    26: 1,
    27: 1,
    29: 0,
    31: 0,
    32: 0,
    36: 1,
    38: -1,
}


def mirror(fen, moves, rotate):
    board, side, *meta = fen.split()
    ranks = [r[::-1] for r in board.split("/")]
    table = str.maketrans("abcdefghi", "ihgfedcba")
    if rotate:
        side = "b" if side == "w" else "w"
        ranks = [row.swapcase() for row in ranks[::-1]]
        table.update(str.maketrans("0123456789", "9876543210"))
    return " ".join(["/".join(ranks), side, *meta]), [m.translate(table) for m in moves]


class Chapter3(unittest.TestCase):
    def test_variant_differences(self):
        self.assertEqual(pyffish.version(), (0, 0, 91))
        diffs = {}
        plies = 0
        for row in cases():
            fen = row["position"]
            game = Game(fen)
            hist = []
            for m in row["moves"].split():
                ff = pyffish.legal_moves("xiangqi", fen, hist)
                self.assertEqual(
                    sorted(game.legal()), sorted(map(from_ff, ff)), (row["case"], hist)
                )
                hist.append(to_ff(m))
                game.push(m)
                plies += 1
            ended, score = pyffish.is_optional_game_end("xiangqi", fen, hist)
            self.assertTrue(ended, row["case"])
            if game.fen().split()[1] == "b":
                score = -score
            red_score = int(score > 0) - int(score < 0)
            if red_score != {"1-0": 1, "0-1": -1, "1/2-1/2": 0}[game.verdict()[0]]:
                diffs[int(row["case"])] = red_score
        self.assertEqual(plies, 335)
        self.assertEqual(diffs, FF_DIFFERENCES)

    def test_transformed_intervals(self):
        for row in cases():
            for rotate in [False, True]:
                with self.subTest(case=row["case"], rotate=rotate):
                    fen, moves = mirror(row["position"], row["moves"].split(), rotate)
                    g, r = Game(fen), Referee(fen)
                    for m in moves:
                        g.push(m)
                        r.push(m)
                    self.assertEqual(g.verdict(), r.verdict())
                    labels = row["red"], row["black"]
                    self.assertEqual(
                        g.verdict()[3:], labels[::-1] if rotate else labels
                    )
