import sys
import unittest

from arena.referee import Referee
from arena.uci import UCI, ProtocolError, position_command
from tests.vectors import A, B

STUB = r"""
import sys,time
mode=sys.argv[1]
for line in sys.stdin:
    cmd=line.strip()
    if cmd=="uci":
        print("id name stub")
        print("option name Clear Hash type button")
        print("option name Threads type spin default 1 min 1 max 2")
        print("uciok",flush=True)
    elif cmd=="isready":print("readyok",flush=True)
    elif cmd=="quit":break
    elif cmd.startswith("go "):
        if mode=="silent":time.sleep(20)
        if mode=="exit":sys.exit(2)
        if mode=="error":print("info string CRITICAL ERROR bad position",flush=True)
        print("bestmove "+mode,flush=True)
"""


def stub(mode):
    return UCI([sys.executable, "-u", "-c", STUB, mode])


class Protocol(unittest.TestCase):
    def test_full_prefix_and_config(self):
        g = Referee()
        with stub("a6a5") as u:
            self.assertEqual(u.name, "stub")
            u.configure(Threads=1)
            with self.assertRaises(ValueError):
                u.configure(**{"Skill Level": 3})
            with self.assertRaises(ValueError):
                u.configure(Threads="1\nquit")
            u.new_game()
            g.push("a3a4")
            self.assertEqual(u.bestmove(g, 100), "a6a5")
            self.assertIn("> position startpos moves a3a4", u.log)
            self.assertNotIn("> setoption name Skill Level value 3", u.log)
        g = Referee(B)
        g.push("a4e4")
        self.assertEqual(position_command(g), "position fen " + B + " moves a4e4")
        self.assertIsNotNone(u.proc.poll())

    def test_bad_response(self):
        for mode in ("0000", "a0a7", "exit", "error"):
            with (
                self.subTest(mode=mode),
                stub(mode) as u,
                self.assertRaises(ProtocolError),
            ):
                u.bestmove(Referee(), 100)

    def test_timeout_and_terminal(self):
        with stub("silent") as u:
            u.timeout = 0.15
            g = Referee(A)
            g.push("a4e4")
            with self.assertRaises(ValueError):
                u.bestmove(g, 10)
            with self.assertRaises(TimeoutError):
                u.bestmove(Referee(), 10)
        self.assertIsNotNone(u.proc.poll())
