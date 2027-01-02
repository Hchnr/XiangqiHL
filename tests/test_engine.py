import tempfile
import unittest
from pathlib import Path

from xq_native import Game, Search, evaluate, roundtrip

from arena.referee import NAMES, START, Referee
from bench.archive import create, merge, publish, read
from bench.openings import canonical
from tests.test_rules import CHECKS, LONG, at
from tests.vectors import PERFT, A, B, C, cases, from_ff, to_ff


def result(r):
    return {pv[0] if pv else "": s for s, pv, exact in r["lines"] if exact}


def play(fen, moves):
    g = Game(fen)
    for m in moves:
        g.push(m)
    return g


class Engine(unittest.TestCase):
    def test_multipv_stable_ties(self):
        g = Game()
        e = Search()
        # A flat evaluator makes every root move tie. Full-window lines must
        # precede later upper bounds even if interrupted during the next depth.
        model = [0] * (14 + 377 + 350)
        model[10] = 1  # LateStart
        e.configure(model)
        for k in (1, 3, len(g.legal())):
            e.clear()
            r = e.run(g, depth=2, nodes=len(g.legal()) + 2, ordering=False,
                      qsearch=False, multi=k)
            self.assertEqual(r["depth"], 1)
            self.assertEqual(
                r["lines"], [(0, [m], i < k) for i, m in enumerate(g.legal())]
            )

    def test_coordinates(self):
        for a in NAMES:
            for b in NAMES:
                if a != b:
                    m = a + b
                    self.assertEqual(roundtrip(from_ff(to_ff(m))), m)
        self.assertEqual(to_ff("a0i9"), "a1i10")

    def test_search(self):
        e = Search()
        for fen in list(PERFT) + [LONG, at(START, 119)]:
            g = Game(fen)
            for depth in [1, 2, 3]:
                with self.subTest(fen=fen, depth=depth):
                    ref = e.run(
                        g,
                        depth=depth,
                        prune=False,
                        iterative=False,
                        ordering=False,
                        table=False,
                        qsearch=False,
                    )
                    full = result(ref)
                    self.assertEqual(set(full), set(g.legal()))
                    best = max(full.values())
                    for opts in [
                        dict(table=False, ordering=False, iterative=False),
                        dict(),
                        dict(multi=128),
                    ]:
                        report = e.run(g, depth=depth, qsearch=False, **opts)
                        self.assertEqual(report["lines"][0][0], best)
                        self.assertEqual(full[report["lines"][0][1][0]], best)
                        if opts.get("multi"):
                            self.assertEqual(result(report), full)
                    self.assertEqual(g.fen(), fen)

    def test_qsearch(self):
        e = Search()
        for fen in (A, B, C):
            g = Game(fen)
            ref = e.run(g, depth=1, prune=False, iterative=False)
            r = e.run(g, depth=1, multi=128)
            self.assertEqual(result(ref), result(r))
        self.assertEqual(result(e.run(Game(A), depth=1))["a4e4"], 29999)
        self.assertEqual(
            e.run(Game(B), depth=1, force="a4e4")["lines"][0][1][:2], ["a4e4", "b6e6"]
        )
        self.assertEqual(
            e.run(Game("4k4/3R5/5R3/9/9/9/4P4/9/9/4K4 b - - 0 1"))["lines"][0][0],
            -30000,
        )
        self.assertEqual(evaluate(Game()), 0)

    def test_warm_history(self):
        e = Search()

        def both(x, y):
            for first, second in [(x, y), (y, x)]:
                e.clear()
                for g in (first, second):
                    a = e.run(g, depth=2, multi=128, qsearch=False)
                    b = e.run(
                        g,
                        depth=2,
                        multi=128,
                        qsearch=False,
                        table=False,
                        ordering=False,
                    )
                    self.assertEqual(result(a), result(b))

        both(Game(at(START, 119)), Game(START))
        g = play(at(LONG, 98), CHECKS[:21])
        both(g, Game(g.fen()))
        for row in cases():
            moves = row["moves"].split()
            r = Referee(row["position"])
            g = Game(row["position"])
            for m in moves:
                self.assertEqual(g.verdict(), r.verdict())
                g.push(m)
                r.push(m)
            self.assertEqual(g.verdict(), r.verdict())
            fresh = Game(g.fen())
            both(g, fresh)
            value = e.run(g, depth=1)["lines"][0][0]
            outcome = r.verdict()[0]
            self.assertEqual(
                value,
                0
                if outcome == "1/2-1/2"
                else 30000
                if (outcome == "1-0") == r.state.red
                else -30000,
            )
            g.pop()
            both(g, Game(g.fen()))
            s = e.run(g, depth=1, force=moves[-1])["lines"][0][0]
            self.assertEqual(s, -value + ((value > 0) - (value < 0)))

    def test_reuse_after_interruption(self):
        model = list(map(int, Path("models/dev595/s259.txt").read_text().split()))
        reused = Search()
        reused.configure(model)
        for fen, limits in (
            (START, dict(nodes=32000)),
            (C, dict(nodes=1, force="b3b7")),
            (B, dict(nodes=511, multi=3)),
            (A, dict(nodes=2048, table=False)),
            (START, dict(nodes=2039, qsearch=False)),
        ):
            # Clearing drops the table and history but retains buffer capacity.
            reused.clear()
            fresh = Search()
            fresh.configure(model)
            game = Game(fen)
            report = reused.run(game, **limits)
            self.assertEqual(report, fresh.run(game, **limits))
            for _, pv, _ in report["lines"]:
                play(fen, pv)  # No stale tail from a longer line may survive.

    def test_node_limits(self):
        e = Search()
        for n in (1, 2000, 32000):
            records = []
            for _ in range(2):
                g = Game()
                e.clear()
                line = []
                for i in range(8):
                    r = e.run(g, nodes=n, depth=64)
                    self.assertEqual(r["nodes"], n)
                    self.assertLessEqual(r["qnodes"], n)
                    g.push(r["lines"][0][1][0])
                    line.append(r)
                records.append(line)
            self.assertEqual(*records)
        with self.assertRaises(ValueError):
            e.run(Game(), force="a0a8")

    def test_canonical(self):
        p = A.split()[0].split("/")
        self.assertEqual(canonical(A), canonical("/".join(r[::-1] for r in p) + " w"))
        self.assertEqual(
            canonical(A),
            canonical("/".join(r[::-1].swapcase() for r in p[::-1]) + " b"),
        )
        self.assertNotEqual(canonical(A), canonical(C))


class Archive(unittest.TestCase):
    def test_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            settings = dict(expected=["p"], colors=["b", "w"])
            create(root, settings)
            with self.assertRaises(FileExistsError):
                create(root, settings)
            games = [dict(pair_id="p", color=c, family_id="f") for c in "wb"]
            (root / "x" / ".pending-0").mkdir(parents=True)
            (root / "x" / ".pending-0" / "manifest.json").write_text("{")
            with self.assertRaisesRegex(ValueError, "missing"):
                merge(root)
            d = publish(root, "x", "p", games)
            self.assertEqual(len(merge(root)), 1)
            publish(root, "y", "p", games)
            self.assertEqual(len(merge(root)), 1)
            publish(root, "z", "p", [dict(r, result="0-1") for r in games])
            with self.assertRaisesRegex(ValueError, "conflicting"):
                merge(root)
            (d / "games.json.gz").write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "digest"):
                read(root, d)
            other = Path(tmp) / "half"
            create(other, settings)
            publish(other, "x", "p", games[:1])
            with self.assertRaisesRegex(ValueError, "incomplete"):
                merge(other)
