import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from arena.referee import START
from bench.confirm import TIERS, check, partition
from learn.duel import aggregate
from learn.model import identity, initial
from learn.propose import propose, seed
from learn.run import accept, record, row


class Selection(unittest.TestCase):
    def test_gate(self):
        self.assertTrue(accept({"score": 0.546875}, {"score": 0.375}))
        self.assertFalse(accept({"score": 0.546874}, {"score": 0.9}))
        self.assertFalse(accept({"score": 1}, {"score": 0.374}))
        games = [
            {"moves": ["a3a4"], "result": "1-0"},
            {"moves": ["g3g4"], "result": "0-1"},
        ]
        p = {"family": "A", "games": games}
        a = aggregate([p])
        self.assertEqual((a["score"], a["different"], a["w"]), (1, 1, 2))
        with self.assertRaises(ValueError):
            aggregate([p, p])

    def test_propose(self):
        parent = seed()
        seen = {identity(initial())}
        a, _m = propose(parent, {}, 1, seen)
        self.assertNotEqual(a["v"], parent["v"])
        self.assertEqual(a["v"], a["manual"])
        self.assertEqual(parent, seed())
        fit = {"deep": [5] * 377}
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

    def test_archived_settings_order(self):
        score = {
            "w": 6,
            "d": 3,
            "l": 1,
            "red": 0.7,
            "black": 0.8,
            "score": 0.75,
            "different": 5,
        }
        record = {
            "n": 9,
            "parent": 3,
            "sha": "0" * 64,
            "parent_score": score,
            "anchor_score": score,
            "kept": True,
            "proposal": {
                "settings": {"lmr": 1, "late": 6},
                "label": "test",
                "changed": 2,
            },
        }
        self.assertEqual(
            row(record), row(json.loads(json.dumps(record, sort_keys=True)))
        )

    def test_paired_calibration(self):
        with patch("bench.confirm.pools", {"ladder": list(range(64))}, create=True):
            for role, engine in [("ladder", "HL"), ("baseline", "B0")]:
                a, b = (set(partition(role, i)) for i in [0, 1])
                self.assertFalse(a & b)
                self.assertEqual(
                    a | b, {(t, i, engine) for t in TIERS for i in range(64)}
                )
                self.assertTrue(all(i % 2 == 0 for _, i, _ in a))

    def test_no_false_draw(self):
        with self.assertRaises(AssertionError):
            check(
                {
                    "start_fen": START,
                    "clock": [10000, 100],
                    "moves": [],
                    "trace": [],
                    "prefix": 0,
                    "final": START,
                    "result": "1/2-1/2",
                    "reason": "limit",
                    "exit": [0, 0],
                }
            )
