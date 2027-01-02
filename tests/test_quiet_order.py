"""Check quiet priors with equal leaf scores so root sorting stays observable."""

import unittest

import xq_native as xq

from arena.referee import State, decode
from hl.layout import DIRECTION, PRIOR, SIZE, SOURCE, V4
from learn.model import O


class QuietOrder(unittest.TestCase):
    def test_both_colours_reconfiguration_and_clamping(self):
        search = xq.Search()
        for size, factor in ((SIZE, 1), (V4, -2000), (SIZE, 2000), (SIZE, 0)):
            model = [0] * size
            model[O["late"]] = 1
            model[O["policy"]] = factor
            for i in range(PRIOR, size):
                # Only populate policy, source and direction. Keep the eval
                # weights, history, context, killers and extensions disabled.
                if i < V4 or i >= SOURCE:
                    model[i] = (37 * i % 101) - 50
            search.configure(model)
            for i, side in enumerate("wbbw"):
                if i == 2:
                    search.clear()
                fen = xq.START.replace(" w ", f" {side} ")
                game = xq.Game(fen)
                board = State.parse(fen).board

                def prior(move):
                    src, dst = decode(move)
                    piece = board[src]
                    value = factor * model[PRIOR + xq.bin(piece, dst)]
                    if size == SIZE:
                        value += model[SOURCE + xq.bin(piece, src)]
                        value += model[DIRECTION + xq.direction(piece, move)]
                    return min(6000, max(-6000, value))

                quiet = [m for m in game.legal() if not board[decode(m)[1]]]
                expected = sorted(quiet, key=prior, reverse=True)
                report = search.run(
                    game, depth=1, multi=64, prune=False, qsearch=False, table=False
                )
                actual = [pv[0] for _, pv, _ in report["lines"] if pv[0] in quiet]
                self.assertEqual(actual, expected)
