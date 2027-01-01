"""Fixed-node admission and same-binary clock bindings without launching engines."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench.archive import encoded
from tune import challenge, retest, timed
from tune.recipes import followup_variants, probe_variants


class Challenge(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        _, self.recipes = probe_variants()
        self.ops = [dict(family_id=str(i), moves=["b0c2"]) for i in range(512)]

    def archive(self, slot, block, results):
        folder = self.root / f"retest{slot}"
        folder.mkdir(exist_ok=True)
        (self.root / f"pilot{slot}.gz").write_bytes(b"pilot")
        label, v = self.recipes[slot]
        cfg = retest.config(self.root, slot, label, v, block=block)
        (folder / "config.json").write_bytes(encoded(cfg))
        (folder / "trial.txt").write_bytes(timed.model_bytes(v))
        ops = self.ops[cfg["first"] : cfg["first"] + cfg["count"]]
        games = [
            dict(result=r, moves=["a3a4"], trace=[[4000, 3100, 3, 0]]) for r in results
        ]
        pairs = [dict(family=op["family_id"], role="retest", games=games) for op in ops]
        path = folder / "pairs.gz"
        path.write_bytes(gzip.compress(encoded(pairs)))
        report = retest.summarize(ops, pairs, path)
        (folder / "report.json").write_bytes(encoded(report))

    @patch.object(retest, "resample", return_value=(0.45, 0.47, 0.55))
    def test_require_complete_slate(self, _):
        def select(blocks):
            return timed.select_retests(self.root, self.ops, self.recipes, blocks)

        with self.assertRaisesRegex(ValueError, "no qualifying"):
            select({})
        self.archive(74, 0, ["1-0", "1-0"])
        with self.assertRaisesRegex(ValueError, "no candidate ahead"):
            select({74: 0})
        self.archive(74, 0, ["1-0", "0-1"])
        blocks = {74: 0, 68: 4}
        with self.assertRaises(FileNotFoundError):
            select(blocks)
        self.archive(68, 4, ["1-0", "0-1"])
        self.assertEqual(select(blocks)[0], 68)
        with self.assertRaisesRegex(ValueError, "inputs"):
            select({74: 4, 68: 0})
        (self.root / "pilot74.gz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "inputs"):
            select(blocks)  # Even the losing slot must still match.

    @patch.object(timed, "run_stages")
    @patch.object(challenge, "Pool")
    @patch.object(challenge, "plan")
    @patch.object(challenge, "load_series")
    @patch.object(retest, "resample", return_value=(0.45, 0.47, 0.55))
    def test_same_binary_and_resume(self, _, load, plan, pool, run):
        base = self.root
        for slot, version in ((68, 7), (74, 6), (84, 7)):
            followups = slot == 84
            _, self.recipes = (followup_variants if followups else probe_variants)()
            load.return_value = (dict(retest=self.ops), None, self.recipes)
            flags = dict(followups=True) if followups else dict(probes=True)
            opponent = "S70" if followups else "S46"
            with self.subTest(slot=slot):
                self.root = base / str(slot)
                self.root.mkdir()
                self.archive(slot, 0, ["1-0", "0-1"])
                plan.return_value = {slot: 0}
                (self.root / "refinements.json").write_bytes(b"selection")
                binary = self.root / "b0"
                binary.write_bytes(b"new build")
                challenge.run(self.root, binary, 1, "pre", followups=followups)
                self.assertEqual(run.call_args.args[-1], ("pre",))
                challenge.run(self.root, binary, 1, "confirm", followups=followups)
                verifier = pool.return_value.__enter__.return_value
                plan.assert_called_with(self.root, verifier, **flags)
                load.assert_called_with(self.root, **flags)
                replay, _ = verifier.starmap.call_args.args
                self.assertTrue(replay.keywords["replay"])
                args, kwargs = run.call_args
                self.assertEqual(args[-1], ("pre", "confirm"))
                roles = [f"S{slot}", opponent]
                self.assertEqual(kwargs["roles"], roles)
                self.assertEqual([args[2][r][0] for r in roles], [str(binary)] * 2)
                self.assertEqual(
                    kwargs["names"][roles[0]], f"XiangqiHL HL v0.0.{version}"
                )
                self.assertEqual(
                    kwargs["names"][opponent],
                    "XiangqiHL HL v0.0.7" if followups else "XiangqiHL HL v0.0.6",
                )
                self.assertEqual(
                    Path(args[2][opponent][-1]),
                    Path(f"models/dev595/{opponent.lower()}.txt").resolve(),
                )
                self.assertEqual(
                    Path(args[2][roles[0]][-1]).read_bytes(),
                    timed.model_bytes(self.recipes[slot][1]),
                )
                manifest = json.loads((args[1] / "manifest.json").read_bytes())
                self.assertEqual(
                    manifest["parent"], challenge.S70 if followups else challenge.S46
                )
                self.assertEqual(
                    manifest["pools"],
                    challenge.FOLLOWUP_SHA if followups else challenge.PROBE_SHA,
                )
                for path in (binary, self.root / "refinements.json"):
                    original = path.read_bytes()
                    path.write_bytes(b"changed")
                    with self.assertRaisesRegex(ValueError, "conflicting archive"):
                        challenge.run(
                            self.root, binary, 1, "confirm", followups=followups
                        )
                    path.write_bytes(original)
