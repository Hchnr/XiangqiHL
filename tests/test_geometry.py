"""Exercise every palace square and horse-leg direction, including back ranks."""

import unittest

import xq_native as xq
from arena.referee import Referee, State, geometry


class Palace(unittest.TestCase):
    def test_horse_checks(self):
        for red in (True, False):
            enemy = "n" if red else "N"
            for x in (3, 4, 5):
                for height in range(3):
                    y = height if red else 9 - height
                    king = x + y * 9
                    other = (3 if x != 3 else 5) + (81 if red else 0)
                    for src in range(90):
                        path = geometry(enemy, src).get(king)
                        if path is None:
                            continue
                        board = [""] * 90
                        board[king], board[other] = ("K", "k") if red else ("k", "K")
                        board[src] = enemy
                        for blocked in (False, True):
                            if blocked:
                                board[path[0]] = enemy.swapcase()
                            fen = State(tuple(board), (), red, 0, 1, not blocked).fen()
                            game = xq.Game(fen)
                            self.assertEqual(game.state()[3], not blocked, fen)
                            self.assertEqual(
                                sorted(game.legal()), sorted(Referee(fen).legal()), fen
                            )


if __name__ == "__main__":
    unittest.main()
