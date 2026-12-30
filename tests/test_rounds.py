import tempfile
import unittest
from pathlib import Path
from learn.run import accept, record
from learn.model import initial, identity
from learn.propose import seed, propose
from learn.duel import aggregate
from unittest.mock import patch
from bench.confirm import check
from arena.referee import START


class Selection(unittest.TestCase):
    def test_gate(self):
        self.assertTrue(accept({"score": 0.546875}, {"score": 0.375}))
        self.assertFalse(accept({"score": 0.546874}, {"score": 0.9}))
        self.assertFalse(accept({"score": 1}, {"score": 0.374}))
        games = [dict(moves=["a3a4"], result="1-0"), dict(moves=["g3g4"], result="0-1")]
        p = dict(family="A", games=games)
        a = aggregate([p])
        self.assertEqual((a["score"], a["different"], a["w"]), (1, 1, 2))
        with self.assertRaises(ValueError):
            aggregate([p, p])

    def test_propose(self):
        parent = seed()
        seen = {identity(initial())}
        a, m = propose(parent, {}, 1, seen)
        self.assertNotEqual(a["v"], parent["v"])
        self.assertEqual(a["v"], a["manual"])
        self.assertEqual(parent, seed())
        fit = dict(deep=[5] * 377)
        r, _ = propose(parent, fit, 3, seen)
        self.assertEqual(r["manual"], initial())
        self.assertNotEqual(r["v"], r["manual"])

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "results.md"
            log.write_text("earlier\n")
            with patch("learn.run.row", side_effect=lambda n: str(n)):
                record(log, [1])
                record(log, [1, 2])
                self.assertTrue(log.read_text().startswith("earlier"))
                self.assertTrue(log.read_text().endswith("1\n2\n"))
                with self.assertRaises(ValueError):
                    record(log, [3, 4])

    def test_no_false_draw(self):
        with self.assertRaises(AssertionError):
            check(
                dict(
                    start_fen=START,
                    clock=[10000, 100],
                    moves=[],
                    trace=[],
                    prefix=0,
                    final=START,
                    result="1/2-1/2",
                    reason="limit",
                    exit=[0, 0],
                )
            )
