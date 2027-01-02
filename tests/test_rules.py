import unittest

import pyffish
from xq_native import Game

from arena.referee import ONGOING, START, Referee
from arena.replay import canonical, record, replay
from tests.vectors import PERFT, A, B, C, cases, from_ff, to_ff

LONG = "4k4/9/9/9/R8/9/4P4/9/9/4K4 w - - 0 1"
CHECKS = [
    "a5a9",
    "e9e8",
    "a9a8",
    "e8e7",
    "a8a7",
    "e7e8",
    "a7a8",
    "e8e7",
    "a8a7",
    "e7e8",
    "a7e7",
    "e8d8",
    "e7d7",
    "d8e8",
    "d7d8",
    "e8e7",
    "d8d7",
    "e7e8",
    "d7d8",
    "e8e7",
    "d8e8",
    "e7d7",
    "e8e7",
    "d7d8",
]


def at(fen, n):
    board, _, fullmove = fen.rsplit(maxsplit=2)
    return f"{board} {n} {fullmove}"


class Rules(unittest.TestCase):
    def line(self, fen, moves=()):
        if isinstance(moves, str):
            moves = moves.split()
        g, r = Game(fen), Referee(fen)
        for m in moves:
            self.assertEqual(g.verdict(), ONGOING)
            self.assertIn(m, g.legal())
            self.assertEqual(sorted(g.legal()), sorted(r.legal()))
            g.push(m)
            r.push(m)
            self.assertEqual(g.fen(), r.state.fen())
            self.assertEqual(g.state()[1], list(r.state.ids))
            self.assertEqual(g.state()[4:], (list(r.state.checks), r.state.skip))
        self.assertEqual(sorted(g.legal()), sorted(r.legal()))
        self.assertEqual(g.verdict(), r.verdict())
        return g

    def test_perft(self):
        for fen, counts in PERFT.items():
            with self.subTest(fen=fen):
                g = self.line(fen)
                self.assertEqual([g.perft(d) for d in range(4)], [1] + counts)
                self.assertEqual(g.verify_undo(), counts[0])
                self.assertEqual(
                    sorted(g.legal()),
                    sorted(from_ff(m) for m in pyffish.legal_moves("xiangqi", fen, [])),
                )
                for m in g.legal():
                    self.assertEqual(from_ff(to_ff(m)), m)

    def test_new_and_discovered_checks(self):
        # A horse lands on a checking square, a rook vacates a horse leg,
        # a horse creates a cannon screen, and a horse uncovers a rook.
        for board, move in (
            ("4k4/9/9/1N7/9/9/9/9/9/3K5", "b6c8"),
            ("4k4/2NR5/9/9/9/9/9/9/9/3K5", "d8d6"),
            ("4k4/9/9/9/2N6/4C4/9/9/9/3K5", "c5e6"),
            ("4k4/9/9/4N4/9/4R4/9/9/9/3K5", "e6d4"),
        ):
            with self.subTest(move=move):
                self.assertTrue(self.line(board + " w - - 0 1", move).state()[3])
        self.assertFalse(self.line(B, "a4a5").state()[3])

    def test_cannon_mate(self):
        g = self.line(A, "a4e4")
        self.assertTrue(g.state()[3])
        self.assertEqual(g.verdict()[:2], ("1-0", "checkmate"))
        self.assertEqual(self.line(B, "a4e4").legal(), ["b6e6"])
        self.assertFalse(self.line(B, "a4e4 b6e6").state()[3])
        safe = set()
        for first in Game(C).legal():
            g = self.line(C, [first])
            wins = []
            for m in g.legal():
                g.push(m)
                if g.verdict()[1] == "checkmate":
                    wins.append(m)
                g.pop()
            if wins:
                self.assertEqual(wins, ["a4e4"])
            else:
                safe.add(first)
        self.assertEqual(
            safe, {"b3b0", "b3d3", "b3e3", "b3b4", "b3b5", "b3b6", "b3b8", "e9e8"}
        )

    def test_leg_eye_and_river(self):
        self.assertIn("b0c2", Game().legal())
        self.assertNotIn(
            "b0c2", self.line("4k4/9/9/9/9/9/9/9/1C7/1N1K5 w - - 0 1").legal()
        )
        self.assertIn("c0e2", Game().legal())
        self.assertNotIn(
            "c0e2", self.line("4k4/9/9/9/9/9/9/9/3C5/2BK5 w - - 0 1").legal()
        )
        g = self.line("4k4/9/9/9/9/2B6/9/9/9/3K5 w - - 0 1")
        self.assertNotIn("c4e6", g.legal())
        self.assertIn("c4e2", g.legal())
        g = self.line(START, "a3a4 a6a5")
        self.assertNotIn("a4b4", g.legal())
        g = self.line(START, "a3a4 a6a5 a4a5 i6i5")
        self.assertIn("a5b5", g.legal())
        self.assertNotIn("a5a4", g.legal())

    def test_screens_and_facing(self):
        for middle, valid in [("9/9", False), ("P8/9", True), ("P8/p8", False)]:
            fen = f"4k4/9/r8/{middle}/9/C8/9/9/3K5 w - - 0 1"
            self.assertEqual("a3a7" in self.line(fen).legal(), valid)
        g = self.line("4k4/9/9/9/4C4/9/9/9/9/4K4 w - - 0 1")
        self.assertNotIn("e5d5", g.legal())
        self.assertIn("e5e8", g.legal())
        self.assertNotIn("e5e9", g.legal())

    def test_sacrifice_countercheck(self):
        fen = "4r4/3k5/9/9/2N6/9/9/9/9/4K4 w - - 0 1"
        self.assertTrue(self.line(fen).state()[3])
        self.assertTrue(self.line(fen, "c5e6").state()[3])
        g = self.line(fen, "c5e6 e9e6")
        self.assertTrue(g.state()[3])
        self.assertEqual(g.state()[4], [0, 0])

    def test_stalemate_and_no_attackers(self):
        g = self.line("4k4/3R5/5R3/9/9/9/4P4/9/9/4K4 b - - 0 1")
        self.assertFalse(g.state()[3])
        self.assertEqual(g.verdict()[:2], ("1-0", "stalemate"))
        fen = "4k4/9/9/9/9/9/9/9/4A4/3K5 w - - 0 1"
        g = self.line(fen)
        self.assertTrue(g.legal())
        self.assertEqual(g.verdict()[1], "insufficient")
        for obj in (g, Referee(fen)):
            with self.assertRaises(ValueError):
                obj.push(g.legal()[0])

    def test_same_board_swapped_ids(self):
        fen = "4k4/9/9/9/9/9/9/9/9/RR1K5 w - - 0 1"
        loop = ["a0a1", "e9f9", "b0a0", "f9e9", "a1b1", "e9f9", "b1b0", "f9e9"]
        g = self.line(fen, loop)
        self.assertEqual(g.state()[1][:2], [2, 1])
        self.assertEqual(g.verdict(), ONGOING)
        g = self.line(fen, loop * 2)
        self.assertEqual(g.verdict(), ("1/2-1/2", "repetition", 0, "free", "free"))
        self.assertEqual(Game(g.fen()).verdict(), ONGOING)
        g.pop()
        self.assertEqual(g.verdict(), ONGOING)

    def test_eleventh_check_and_capture(self):
        g = self.line(LONG, CHECKS)
        self.assertEqual(g.state()[4], [12, 0])
        for i in range(24, 17, -1):
            self.assertEqual(int(g.fen().split()[4]), min(20, i))
            self.assertEqual(g.state()[5], i in (21, 23))
            self.assertEqual(g.pop(), CHECKS[i - 1])
        g = self.line(LONG, CHECKS[:21] + ["e7e8"])
        self.assertEqual(g.state()[4:], ([0, 0], False))
        self.assertEqual(g.fen().split()[4], "0")
        self.assertEqual(g.verdict(), ONGOING)

    def test_limit_priority(self):
        self.assertEqual(self.line(at(START, 118), "b0c2").verdict(), ONGOING)
        self.assertEqual(self.line(at(START, 119), "b0c2").verdict()[1], "limit")
        self.assertEqual(self.line(at(A, 119), "a4e4").verdict()[1], "checkmate")
        fen = "4k4/R8/5R3/9/9/9/4P4/9/9/4K4 w - - 119 1"
        self.assertEqual(self.line(fen, "a8d8").verdict()[1], "stalemate")
        sample = list(cases())[10]
        g = self.line(at(sample["position"], 112), sample["moves"])
        self.assertEqual(g.verdict()[:2], ("0-1", "repetition"))
        self.assertEqual(g.fen().split()[4], "120")

    def test_invalid_inputs_atomic(self):
        for kind in [Game, Referee]:
            for fen in (
                "bad",
                "9/9/9/9/9/9/9/9/9/9 w",
                "4k4/9/9/9/9/9/9/9/9/4K4 w",
                START.replace(" w ", " z "),
                at(START, 121),
                START + " extra",
                "4k4/9/9/9/9/9/9/9/1P7/3K5 w",
                "4k4/9/9/9/9/9/9/9/1B7/3K5 w",
                "4k4/9/9/9/9/9/9/9/1A7/3K5 w",
                "4k4/9/9/9/9/9/9/9/RRR6/3K5 w",
            ):
                with self.assertRaises(ValueError):
                    kind(fen)
            g = kind()
            with self.assertRaises(IndexError):
                g.pop()
            for m in ("b0b3", "a0a0", "j8a6", "b3b10", "a6a5", "a0a1\n", "0000"):
                with self.assertRaises(ValueError):
                    g.push(m)
            self.assertEqual(sorted(g.legal()), sorted(Game().legal()))

    def test_chapter3(self):
        samples = list(cases())
        self.assertEqual([int(x["case"]) for x in samples], list(range(1, 40)))
        grades = ["free", "chase", "check"]
        for row in samples:
            with self.subTest(case=row["case"]):
                fen = row["position"]
                moves = row["moves"].split()
                g = self.line(fen, moves)
                r, b = row["red"], row["black"]
                expect = (
                    "1/2-1/2"
                    if r == b
                    else "1-0"
                    if grades.index(r) < grades.index(b)
                    else "0-1"
                )
                v = g.verdict()
                self.assertEqual(v[:2], (expect, "repetition"))
                self.assertEqual(v[3:], (r, b))
                self.assertEqual(v[2], {"15": 1, "16": 2}.get(row["case"], 0))
                g.pop()
                self.assertEqual(g.verdict(), ONGOING)
                g.push(moves[-1])
                self.assertEqual(g.verdict(), v)
                data = record(fen, moves)
                self.assertEqual(canonical(replay(data)), canonical(record(fen, moves)))
                self.assertEqual(data["verdict"], list(v))

    def test_replay_rejects_tampering(self):
        for field in ("frames", "verdict", "final", "rules"):
            r = record(A, ["a4e4"])
            if field == "frames":
                r[field][0][1] = "wrong"
            else:
                r[field] = "wrong"
            with self.assertRaises(ValueError):
                replay(r)
        with self.assertRaisesRegex(ValueError, "ply 2"):
            record(A, ["a4e4", "e9e8"])
