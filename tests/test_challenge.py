"""Fixed-node admission and same-binary clock bindings without launching engines."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench.archive import encoded
from tune import challenge, retest, timed
from tune.openings import (
    BONUS_SHA,
    CAPTURES_SHA,
    COMBINED_SHA,
    CONTINUATION_SHA,
    ENDTEMPO_SHA,
    EXPOSURE_SHA,
    FOLLOWUP_SHA,
    FRONTIER_SHA,
    PHASE_SHA,
    PROBE_SHA,
    PROTECT_SHA,
    QDEPTH_SHA,
    QFILTER_SHA,
    QREPLY_SHA,
    QTEMPO_SHA,
    RELABEL_SHA,
    RESIDUAL_SHA,
    RETREAT_SHA,
    ROOT_REDUCTION_SHA,
    SCALE_SHA,
    SCOUT_SHA,
    TEMPO_SHA,
    WING_SHA,
)
from tune.recipes import probe_variants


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
        for slot, version, group, pool_id, opponent, parent_version in (
            (68, 7, "probes", PROBE_SHA, "S46", 6),
            (74, 6, "probes", PROBE_SHA, "S46", 6),
            (84, 7, "followups", FOLLOWUP_SHA, "S70", 7),
            (88, 8, "frontier", FRONTIER_SHA, "S70", 7),
            (157, 12, "scale", SCALE_SHA, "S156", 11),
            (181, 13, "phase", PHASE_SHA, "S156", 11),
            (189, 13, "combined", COMBINED_SHA, "S156", 11),
            (197, 14, "scout", SCOUT_SHA, "S156", 11),
            (205, 11, "retreat", RETREAT_SHA, "S156", 11),
            (211, 13, "retreat", RETREAT_SHA, "S156", 11),
            (213, 15, "wing", WING_SHA, "S156", 11),
            (221, 11, "relabel", RELABEL_SHA, "S156", 11),
            (236, 11, "residual", RESIDUAL_SHA, "S225", 11),
            (237, 16, "tempo", TEMPO_SHA, "S225", 11),
            (245, 16, "bonus", BONUS_SHA, "S244", 16),
            (253, 16, "qdepth", QDEPTH_SHA, "S225", 11),
            (261, 16, "captures", CAPTURES_SHA, "S259", 16),
            (269, 17, "continuation", CONTINUATION_SHA, "S259", 16),
            (270, 16, "protect", PROTECT_SHA, "S259", 16),
            (271, 16, "rootreduction", ROOT_REDUCTION_SHA, "S259", 16),
            (279, 16, "qfilter", QFILTER_SHA, "S259", 16),
            (287, 16, "exposure", EXPOSURE_SHA, "S259", 16),
            (295, 16, "qreply", QREPLY_SHA, "S259", 16),
            (301, 16, "qtempo", QTEMPO_SHA, "S259", 16),
            (309, 18, "endtempo", ENDTEMPO_SHA, "S259", 16),
        ):
            if group == "frontier":
                # Exercise the v8 handshake independently of candidate ordering.
                self.recipes = {slot: ("v8", probe_variants()[1][70][1] + [0, 0])}
            else:
                _, self.recipes = challenge.SERIES[group].models()
            load.return_value = (dict(retest=self.ops), None, self.recipes)
            with self.subTest(slot=slot):
                self.root = base / str(slot)
                self.root.mkdir()
                self.archive(slot, 0, ["1-0", "0-1"])
                plan.return_value = {slot: 0}
                (self.root / "refinements.json").write_bytes(b"selection")
                binary = self.root / "b0"
                binary.write_bytes(b"new build")
                challenge.run(self.root, binary, 1, "pre", group=group)
                self.assertEqual(run.call_args.args[-1], ("pre",))
                challenge.run(self.root, binary, 1, "confirm", group=group)
                verifier = pool.return_value.__enter__.return_value
                plan.assert_called_with(self.root, verifier, group=group)
                load.assert_called_with(self.root, group)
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
                    f"XiangqiHL HL v0.0.{parent_version}",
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
                    manifest["parent"],
                    getattr(challenge, opponent),
                )
                self.assertEqual(manifest["pools"], pool_id)
                if group in ("qdepth", "captures", "rootreduction"):
                    # S244 and S259 even advertise the same UCI model version.
                    # The manifest must still bind the exact opponent.
                    path = args[1] / "manifest.json"
                    original = path.read_bytes()
                    path.write_bytes(encoded(dict(manifest, parent=challenge.S244)))
                    with self.assertRaisesRegex(ValueError, "conflicting archive"):
                        challenge.run(self.root, binary, 1, "confirm", group=group)
                    path.write_bytes(original)
                for path in (binary, self.root / "refinements.json"):
                    original = path.read_bytes()
                    path.write_bytes(b"changed")
                    with self.assertRaisesRegex(ValueError, "conflicting archive"):
                        challenge.run(self.root, binary, 1, "confirm", group=group)
                    path.write_bytes(original)
