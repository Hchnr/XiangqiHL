"""Single-host development clocks and 4k selection integrity."""

import gzip
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

from arena.referee import START
from bench.archive import digest, encoded
from learn.duel import aggregate
from learn.model import identity
from tune import timed


class Timed(unittest.TestCase):
    def test_pair_headers(self):
        op = dict(family_id="one", seed=1, moves=[])
        games = []
        for color, players in (("w", timed.ROLES), ("b", timed.ROLES[::-1])):
            games.append(
                dict(
                    color=color,
                    pair_id="p",
                    engine_ids=players,
                    family_id="one",
                    seed=1,
                    start_fen=START,
                    moves=[],
                    prefix=0,
                    clock=[10000, 100],
                    trace=[],
                    final=START,
                    failure=dict(side=0),
                    result="0-1",
                )
            )
        self.assertEqual(timed.verify(op, "p", games)["games"], games)
        for bad in (games[:1], games[::-1], [games[0], games[0]]):
            with self.assertRaises(ValueError):
                timed.verify(op, "p", bad)
        for field, val in (
            ("clock", [0, 0]),
            ("seed", 2),
            ("family_id", "other"),
            ("pair_id", "wrong"),
            ("engine_ids", timed.ROLES[::-1]),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                timed.verify(op, "p", [{**games[0], field: val}, games[1]])

    def test_retest_binding(self):
        pools = {"screen": [dict(family_id=str(i)) for i in range(6400)]}
        _, recipes = timed.variants()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for slot, start in timed.BLOCKS.items():
                folder = root / f"retest{slot:02}"
                folder.mkdir()
                start *= 64
                cfg = dict(
                    slot=slot,
                    model=identity(recipes[slot][1]),
                    parent=timed.PARENT,
                    pools=timed.SHA,
                    nodes=timed.NODES,
                    first=start,
                    count=timed.COUNT,
                )
                (folder / "config.json").write_bytes(encoded(cfg))
                pairs = [
                    dict(
                        role="retest",
                        family=op["family_id"],
                        games=[
                            dict(result="1-0", moves=["a3a4"]),
                            dict(result="0-1", moves=["c3c4"]),
                        ],
                    )
                    for op in pools["screen"][start : start + timed.COUNT]
                ]
                path = folder / "pairs.gz"
                path.write_bytes(gzip.compress(encoded(pairs)))
                report = dict(pairs_sha=digest(path), **aggregate(pairs))
                (folder / "report.json").write_bytes(encoded(report))
            winner, v, _ = timed.select(root, pools)
            self.assertEqual(winner, min(timed.BLOCKS))
            self.assertEqual(v, recipes[winner][1])
            report["score"] = 0.6
            (folder / "report.json").write_bytes(encoded(report))
            with self.assertRaisesRegex(ValueError, "pairs"):
                timed.select(root, pools)
            path.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "inputs"):
                timed.select(root, pools)

    @unittest.skipUnless(find_spec("numpy"), "bootstrap requires NumPy")
    def test_accounting_with_odd_prefix(self):
        # Black moves first. Trial is red in game 0 and black in game 1.
        games = [
            dict(
                result=r,
                prefix=9,
                moves=["a"] * 11,
                trace=[dict(nodes=100), dict(nodes=200)],
            )
            for r in ("1-0", "0-1")
        ]
        games[1]["trace"] = [dict(nodes=350), dict(nodes=400)]
        games[1]["failure"] = dict(side=0)
        out = timed.summary(
            [dict(moves=["b0c2"])], [(dict(family="one", games=games), "hash")]
        )
        self.assertEqual(out["nodes"], [550, 500])
        self.assertEqual(out["moves"], [2, 2])
        self.assertEqual(out["faults"], 1)
        self.assertEqual(out["lower95"], 1)
