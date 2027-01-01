import tempfile
import unittest
from pathlib import Path

from xq_native import Game, Search, __file__ as native
from arena.referee import Referee
from arena.uci import UCI
from bench.match import command, debit, think
from bench.ledger import append
from bench.pilot import identify
from bench.selfplay import probe
from bench.openings import sample, SEED
from tests.vectors import B, C
from tests.test_rules import LONG, CHECKS, at


class Workflow(unittest.TestCase):
    def test_clock_and_bounded_search(self):
        self.assertEqual(debit(100, 100, 3), 3)
        self.assertEqual(debit(100, 101, 3), -1)
        self.assertEqual(
            command(1, [10000000000, 7000000000], 100000000, 0),
            "go wtime 10000 btime 7000 winc 100 binc 100",
        )
        exe = Path(native).with_name("b0")
        for fen in [B, C]:
            r = Referee(fen)
            if fen == B:
                r.push("a4e4")
            with UCI([exe]) as u:
                u.new_game()
                m, h = think(u, r, r.legal(), "go nodes 2000")
                self.assertIn(m, r.legal())
                self.assertEqual(h["nodes"], 2000)
                self.assertGreater(h["qnodes"], 0)
                u.new_game()
                self.assertEqual(m, u.bestmove(r, 2000))
                u.configure(Table=False, Ordering=False, QSearch=False)
                _, h = think(u, r, r.legal(), "go nodes 2000")
                self.assertEqual(h["qnodes"], 0)
                self.assertIn(think(u, r, r.legal(), "go movetime 10")[0], r.legal())
            self.assertEqual(u.proc.returncode, 0)

    def test_fast_reply_only_on_unrestricted_game_clock(self):
        exe = Path(native).with_name("b0")
        forced = Referee(B)
        forced.push("a4e4")
        self.assertEqual(forced.legal(), ["b6e6"])
        clock = "go wtime 10000 btime 10000 winc 100 binc 100"
        with UCI([exe, "--model", "models/dev595/s70.txt"]) as u:
            u.new_game()
            u.configure(FastReply=True)
            m, info = think(u, forced, forced.legal(), clock)
            self.assertEqual((m, info["depth"], info["nodes"]), ("b6e6", 1, 2))
            for cmd in ("go nodes 2000", clock + " nodes 2000"):
                _, info = think(u, forced, forced.legal(), cmd)
                self.assertEqual(info["nodes"], 2000)
            for cmd in ("go depth 3", clock + " depth 3"):
                _, info = think(u, forced, forced.legal(), cmd)
                self.assertEqual(info["depth"], 3)
            # MultiPV and explicit movetime remain analysis requests.
            _, info = think(u, forced, forced.legal(), "go movetime 50")
            self.assertGreater(info["nodes"], 2)
            u.configure(MultiPV=2)
            _, info = think(u, forced, forced.legal(), clock)
            self.assertGreater(info["nodes"], 2)
            u.configure(MultiPV=1)
            start = Referee()
            _, info = think(u, start, start.legal(), clock)
            self.assertGreater(info["depth"], 1)
            u.configure(FastReply=False)
            _, info = think(u, forced, forced.legal(), clock)
            self.assertGreater(info["nodes"], 2)

    def test_solved_before_limit(self):
        g = Game("4P4/3kC4/9/9/9/2B3B2/9/9/9/4K4 b - - 118 154")
        row = probe(Search(), g, 32000, "test", 0, "fast")
        self.assertEqual(row["depth_done"], 64)
        self.assertLess(row["nodes"], 32000)
        self.assertIn(row["root_move"], g.legal())

    def test_prior_checks_change_search(self):
        g = Game(at(LONG, 99))
        r = Referee(at(LONG, 99))
        for m in CHECKS[:21]:
            g.push(m)
            r.push(m)
        self.assertEqual(g.state()[4:], (list(r.state.checks), r.state.skip))
        fresh = Game(g.fen())
        self.assertNotEqual(fresh.state()[4:], g.state()[4:])
        e = Search()
        for x in (g, fresh, fresh, g):
            actual = e.run(x, depth=1, multi=128, qsearch=False)
            by_move = {pv[0]: score for score, pv, exact in actual["lines"]}
            ref = Referee(g.fen()) if x == fresh else r
            for m in x.legal():
                ref.push(m)
                if ref.verdict()[1] == "limit":
                    self.assertEqual(by_move[m], 0)
                ref.pop()
        a = e.run(fresh, depth=1, multi=128, qsearch=False, force=CHECKS[21])
        b = e.run(g, depth=1, multi=128, qsearch=False, force=CHECKS[21])
        self.assertEqual(a["lines"][0][0], 0)
        self.assertNotEqual(b["lines"][0][0], 0)

    def test_opportunities(self):
        for fen, expected in [(B, {"a4e4"}), (C, {"b3b5", "b3b6", "b3b8"})]:
            g = Game(fen)
            before = g.state()
            self.assertEqual(
                {m for theme, m, r in identify(g) if theme == "cannon" and r["legal"]},
                expected,
            )
            self.assertEqual(before, g.state())
        self.assertEqual(sample(SEED), sample(SEED))
        self.assertTrue(8 <= len(sample(SEED)) <= 16)

    def test_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "log.md"
            self.assertTrue(append(p, "seed", "first"))
            self.assertFalse(append(p, "seed", "first"))
            with self.assertRaises(ValueError):
                append(p, "seed", "changed")
            self.assertTrue(append(p, "second", "more"))
            self.assertEqual(p.read_text().count("first"), 1)
