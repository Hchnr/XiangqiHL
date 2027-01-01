"""Single-host development clocks and 4k selection integrity."""

import gzip
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

from arena.referee import START
from bench.archive import encoded
from tune import timed


class Timed(unittest.TestCase):
    def test_ablation_is_order_only(self):
        from hl.layout import PRIOR, V4, SOURCE, SIZE
        from learn.model import O, engine

        base, recipes = timed.variants()
        v = recipes[46][1]
        control = timed.control_model(v, base)
        engine(control)
        self.assertEqual(control, base + [5, 3, 10, 1])
        changed = {i for i, (x, y) in enumerate(zip(v, control, strict=True)) if x != y}
        self.assertTrue(changed)
        permitted = {O["policy"], *range(PRIOR, V4), *range(SOURCE, SIZE)}
        self.assertFalse(changed - permitted)
        with self.assertRaisesRegex(ValueError, "ablation"):
            timed.control_model(recipes[48][1], base)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_bytes(b"{}")
            (root / "ablate-000.gz").write_bytes(b"old")
            with self.assertRaisesRegex(ValueError, "control binding"):
                timed.preflight(root)

    @unittest.skipUnless(find_spec("numpy"), "bootstrap requires NumPy")
    def test_batched_resampling_matches_full_draws(self):
        import numpy as np

        reps = 1157
        # Unsorted strata, odd block sizes, a singleton, and partial last batches.
        keys = ["r"] * 95 + ["c"] * 153 + ["p"] * 7 + ["k"]
        values = [(i % 9 - 4) / 4 for i in range(len(keys))]
        quantiles = [0, 0.025, 0.05, 0.5, 0.975, 1]
        for seed in (12, 41903001):
            rng = np.random.default_rng(seed)
            totals = np.zeros(reps)
            for key in sorted(set(keys)):
                block = [v for v, k in zip(values, keys) if k == key]
                totals += rng.choice(block, (reps, len(block))).sum(1)
            reference = [float(np.quantile(totals / len(values), q)) for q in quantiles]
            self.assertEqual(
                timed.resample(values, keys, quantiles, reps, seed), reference
            )

    def test_archive_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            timed.preflight(root)
            path = root / "smoke-000.gz"
            path.write_bytes(b"old")
            with self.assertRaisesRegex(ValueError, "manifest"):
                timed.preflight(root)
            (root / "manifest.json").write_bytes(b"{}")
            timed.preflight(root)
            report = root / "smoke.json"
            report.write_bytes(encoded(dict(files=[timed.digest(path)] * 64)))
            with self.assertRaisesRegex(ValueError, "smoke-001"):
                timed.preflight(root)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "smoke-000"):
                timed.preflight(root)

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

    @unittest.skipUnless(find_spec("numpy"), "bootstrap requires NumPy")
    def test_retest_binding(self):
        pools = {
            "screen": [dict(family_id=str(i), moves=["b0c2"]) for i in range(6400)]
        }
        _, recipes = timed.variants()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for slot, start in timed.BLOCKS.items():
                folder = root / f"retest{slot:02}"
                folder.mkdir()
                start *= 64
                (root / f"pilot{slot:02}.gz").write_bytes(b"pilot")
                cfg = timed.config(root, slot, *recipes[slot])
                (folder / "trial.txt").write_bytes(timed.model_bytes(recipes[slot][1]))
                (folder / "config.json").write_bytes(encoded(cfg))
                pairs = [
                    dict(
                        role="retest",
                        family=op["family_id"],
                        games=[
                            dict(
                                result="1-0",
                                moves=["a3a4"],
                                trace=[[4000, 3200, 3, 28]],
                            ),
                            dict(
                                result="0-1",
                                moves=["c3c4"],
                                trace=[[4000, 3000, 3, 28]],
                            ),
                        ],
                    )
                    for op in pools["screen"][start : start + timed.COUNT]
                ]
                path = folder / "pairs.gz"
                path.write_bytes(gzip.compress(encoded(pairs)))
                report = timed.summarize(
                    pools["screen"][start : start + timed.COUNT], pairs, path
                )
                (folder / "report.json").write_bytes(encoded(report))
            winner, v, _ = timed.select(root, pools)
            self.assertEqual(winner, min(timed.BLOCKS))
            self.assertEqual(v, recipes[winner][1])
            pairs[0]["games"][0]["trace"][0][0] = 3900
            with self.assertRaisesRegex(ValueError, "node budget"):
                timed.validate(pools["screen"][start], pairs[0])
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
