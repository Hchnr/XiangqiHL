import random
import unittest
import xq_native as xq
from arena.referee import State, decode
from tests.vectors import PERFT


class FastPath(unittest.TestCase):
    def test_move_witness(self):
        rng = random.Random(72108)
        for start in PERFT:
            for _ in range(8):
                g = xq.Game(start)
                for _ in range(80):
                    caps, any_move, exists, pieces, attackers, signature = g.captures()
                    legal = g.legal()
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
