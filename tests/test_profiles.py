import unittest
from pathlib import Path

import xq_native as xq
from arena.referee import Referee
from arena.uci import UCI
from bench.profiles import DEFAULT, restore
from learn.model import identity, engine
from tests.vectors import A, B, C


class Released(unittest.TestCase):
    def test_reconstruction(self):
        versions = restore(DEFAULT)
        self.assertEqual(len({identity(v) for v in versions.values()}), 101)
        for v in versions.values():
            e = engine(v)
            self.assertEqual(e.run(xq.Game(A), depth=1)["lines"][0][0], 29999)
            self.assertEqual(
                e.run(xq.Game(B), depth=1, force="a4e4")["lines"][0][1][1], "b6e6"
            )
        champion = list(map(int, (DEFAULT / "selected.txt").read_text().split()))
        manual = list(map(int, (DEFAULT / "no_fit.txt").read_text().split()))
        self.assertEqual(champion, versions[96])
        self.assertEqual(champion[:14], manual[:14])
        self.assertEqual(sum(a != b for a, b in zip(champion, manual)), 211)

    def test_deployed_uci(self):
        for filename in ("selected.txt", "no_fit.txt"):
            path = DEFAULT / filename
            e = engine(list(map(int, path.read_text().split())))
            with UCI([Path(xq.__file__).with_name("b0"), "--model", path]) as u:
                u.configure(Hash=1)
                for fen in (xq.START, C):
                    u.new_game()
                    e.clear()
                    ref, g = Referee(fen), xq.Game(fen)
                    for _ in range(10):
                        if g.verdict()[0] != "*":
                            break
                        got = u.bestmove(ref, 2000)
                        self.assertEqual(
                            got, e.run(g, nodes=2000, depth=64)["lines"][0][1][0]
                        )
                        ref.push(got)
                        g.push(got)
                    self.assertEqual(ref.verdict(), g.verdict())
