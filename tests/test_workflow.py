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

    def test_adaptive_time_uses_only_the_moving_sides_game_clock(self):
        exe = Path(native).with_name("b0")
        # Both quiet king moves reach the draw limit, so all 64 completed
        # iterations agree. Check the actual target, never scheduler latency.
        quiet = "3k5/9/9/9/9/9/9/9/R8/5K3 b - - 119 1"
        forced = quiet.replace("5K3", "4K4")
        checked = "4k4/9/9/9/3P5/9/9/9/4R4/3K5 b - - 119 1"
        self.assertEqual(len(Referee(quiet).legal()), 2)
        self.assertEqual(Referee(forced).legal(), ["d9d8"])
        self.assertEqual(len(Referee(checked).legal()), 2)
        with UCI([exe, "--model", "models/dev595/s156.txt"]) as u:
            self.assertIn("< option name AdaptiveTime type check default false", u.log)

            def run(ms=1400, extra="", fen=quiet):
                u.new_game()
                u._send("position fen " + fen)
                u._send(f"go wtime 2000 btime {ms} winc 0 binc 100{extra}")
                lines = u._until(lambda s: s.startswith("bestmove"))
                self.assertIn(lines[-1].split()[1], Referee(fen).legal())
                return lines

            reference = [run(extra=s) for s in (" nodes 50", " depth 6")]
            self.assertNotIn("adaptive_ms", "\n".join(run()))
            u.configure(AdaptiveTime=True)
            self.assertEqual(
                [run(extra=s) for s in (" nodes 50", " depth 6")], reference
            )
            for ms, target in ((1400, 100), (5000, 203)):
                self.assertIn(f"info string adaptive_ms {target}", run(ms))
            for lines in (
                run(1399),
                run(5001),
                run(extra=" movetime 20"),
                run(extra=" depth 6 nodes 0"),
                run(fen=checked),
                run(fen=forced),
            ):
                self.assertNotIn("adaptive_ms", "\n".join(lines))
            u.configure(FastReply=True)
            self.assertTrue(run(fen=forced)[0].startswith("info depth 1 "))
            u.configure(MultiPV=2)
            self.assertNotIn("adaptive_ms", "\n".join(run()))
            u.configure(MultiPV=1, AdaptiveTime=False)
            self.assertNotIn("adaptive_ms", "\n".join(run()))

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
