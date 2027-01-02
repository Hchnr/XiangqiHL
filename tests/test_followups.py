"""Frozen opponents, independent retests and direct comparisons against R595."""

import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench.archive import digest, encoded
from hl.layout import SIZE
from learn.model import engine, identity
from tune import challenge, retest, screen
from tune.openings import (
    DIRECT225_SHA,
    DIRECT244_SHA,
    DIRECT259_SHA,
    DIRECT266_SHA,
    FOLLOWUP_SHA,
    FOLLOWUP_SIZES,
    PROBE_SHA,
    RESIDUAL_SHA,
    SHA,
)
from tune.recipes import (
    FOLLOWUPS,
    PARENT,
    RESIDUAL,
    S46,
    S70,
    S156,
    S225,
    S244,
    S259,
    S266,
    capture_variants,
    followup_variants,
    probe_variants,
    qdepth_variants,
    read,
    relabel_variants,
    tempo_variants,
    window_variants,
)


class Followups(unittest.TestCase):
    def residual(self):
        spec = screen.SERIES["residual"]
        base, models = spec.models()
        pools = {
            k: [dict(family_id=f"{k}{i}") for i in range(n)]
            for k, n in spec.sizes.items()
        }
        return pools, base, models

    def test_residual_opponents_and_blocks(self):
        spec = screen.SERIES["residual"]
        pools, base, models = self.residual()
        parent = read("models/dev595/s225.txt", S225, SIZE + 8 + 588 + 225 + 1)
        self.assertEqual(identity(base), PARENT)
        self.assertEqual(list(models), list(range(229, 237)))
        self.assertEqual(spec.sizes, screen.SERIES["relabel"].sizes)
        self.assertNotEqual(spec.sha, screen.pool_sha(228))
        self.assertEqual(screen.parent_sha(228), S156)
        self.assertEqual(retest.slate("residual"), (RESIDUAL, (0, 4)))
        scores = {}
        for slot, (_, v) in models.items():
            self.assertEqual(screen.pool_sha(slot), RESIDUAL_SHA)
            self.assertEqual(screen.parent_sha(slot), S225)
            self.assertEqual(len(v), len(parent))
            self.assertNotEqual(v, parent)
            tasks = screen.jobs(pools, slot, v, base)
            self.assertTrue(all(t[2] == parent for t in tasks[:64]))
            self.assertTrue(all(t[2] == base for t in tasks[64:]))
            scores[slot] = dict(
                passed=True, screen=dict(score=0.6), anchor=dict(score=0.5)
            )
        self.assertEqual(retest.allocate(scores, group="residual"), {229: 0, 230: 4})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            retest.allocate(scores, group="relabel")
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [228, 229], False)

    def test_residual_retest_parent(self):
        pools, base, models = self.residual()
        slot, block = 236, 4
        v = models[slot][1]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(retest, "load_series", return_value=(pools, base, models)),
            patch.object(retest, "verify_record", return_value=dict(passed=True)),
            patch.object(retest, "run_block") as play,
        ):
            root = Path(tmp)
            pilot = root / f"pilot{slot}.gz"
            pilot.write_bytes(gzip.compress(b"{}"))
            selection = root / "refinements.json"
            cfg = dict(
                pools=RESIDUAL_SHA, pilots={slot: digest(pilot)}, blocks={slot: block}
            )
            selection.write_bytes(encoded(dict(cfg, parent=S156)))
            with self.assertRaisesRegex(ValueError, "verified selection"):
                retest.run(root, slot, None, block=block)
            play.assert_not_called()
            selection.write_bytes(encoded(dict(cfg, parent=S225)))
            retest.run(root, slot, None, block=block)
            _, config, ops, candidate, opponent, _ = play.call_args.args
            self.assertEqual((config["parent"], identity(opponent)), (S225, S225))
            self.assertEqual((config["pools"], config["nodes"]), (RESIDUAL_SHA, 4000))
            self.assertEqual((ops, candidate), (pools["retest"][256:], v))

    def test_direct_baseline_uses_the_unused_block(self):
        base, candidates = probe_variants()
        ops = [{"family_id": str(i)} for i in range(1024)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            retest, "load_series", return_value=({"retest": ops}, base, candidates)
        ), patch.object(retest, "run_block") as run:
            root = Path(tmp)
            selection = root / "refinements.json"
            selection.write_bytes(encoded(dict(blocks={71: 0, 70: 4, 69: 8})))
            retest.baseline(root, None)
            folder, cfg, held, model, opponent, _ = run.call_args.args
            self.assertEqual(folder, root / "baseline70")
            self.assertEqual((cfg["pools"], cfg["nodes"]), (PROBE_SHA, 4000))
            self.assertEqual((identity(model), identity(opponent)), (S70, PARENT))
            self.assertEqual(held, ops[768:])
            selection.write_bytes(encoded(dict(blocks={68: 12})))
            with self.assertRaisesRegex(ValueError, "overlaps"):
                retest.baseline(root, None)
            run.assert_called_once()

    def test_window_direct_comparison(self):
        base, candidates = window_variants()
        ops = [{"family_id": str(i)} for i in range(768)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            retest, "load_series", return_value=({"retest": ops}, base, candidates)
        ), patch.object(retest, "run_block") as run:
            root = Path(tmp)
            path = root / "refinements.json"
            valid = dict(pools=screen.pool_sha(156), parent=S70, blocks={156: 0})
            for change, msg in (
                (dict(pools=PROBE_SHA), "selection"),
                (dict(parent=S46), "selection"),
                (dict(blocks={155: 0}), "selection"),
                (dict(blocks={156: 0, 155: 8}), "overlaps"),
            ):
                path.write_bytes(encoded(valid | change))
                with self.assertRaisesRegex(ValueError, msg):
                    retest.baseline(root, None, slot=156)
            run.assert_not_called()
            path.write_bytes(encoded(valid))
            retest.baseline(root, None, slot=156)
            folder, cfg, held, model, opponent, _ = run.call_args.args
            self.assertEqual(folder, root / "baseline156")
            self.assertEqual((cfg["first"], cfg["nodes"]), (512, 4000))
            self.assertEqual((identity(model), identity(opponent)), (S156, PARENT))
            self.assertEqual(held, ops[512:])

    def test_relabel_direct_comparison_uses_fresh_pool(self):
        self.check_direct(relabel_variants, 225, 222, S225, S156, DIRECT225_SHA)

    def test_tempo_direct_comparison_uses_fresh_pool(self):
        self.check_direct(tempo_variants, 244, 243, S244, S225, DIRECT244_SHA)

    def test_qdepth_direct_comparison_uses_fresh_pool(self):
        self.check_direct(qdepth_variants, 259, 253, S259, S225, DIRECT259_SHA)

    def test_captures_direct_comparison_uses_fresh_pool(self):
        self.check_direct(capture_variants, 266, 268, S266, S259, DIRECT266_SHA)

    def check_direct(self, variants, slot, other, expected, parent, pool_id):
        base, candidates = variants()
        ops = [{"family_id": f"new-{i}"} for i in range(256)]
        old = [{"family_id": str(i)} for i in range(512)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            retest, "load_series", return_value=({"retest": old}, base, candidates)
        ), patch.object(
            retest, "rebuild", return_value=encoded(dict(retest=ops))
        ) as fresh, patch.object(retest, "run_block") as run:
            root = Path(tmp)
            selection = root / "refinements.json"
            valid = dict(
                pools=screen.pool_sha(slot), parent=parent, blocks={slot: 0, other: 4}
            )
            for change in (
                dict(pools=pool_id), dict(parent=S70), dict(blocks={other: 4})
            ):
                selection.write_bytes(encoded(valid | change))
                with self.assertRaisesRegex(ValueError, "inconsistent selection"):
                    retest.baseline(root, None, slot=slot)
            fresh.assert_not_called()
            run.assert_not_called()
            selection.write_bytes(encoded(valid))
            retest.baseline(root, None, slot=slot)
            fresh.assert_called_once_with(None, group=f"direct{slot}")
            folder, cfg, held, model, opponent, _ = run.call_args.args
            self.assertEqual(folder, root / f"baseline{slot}")
            self.assertEqual((cfg["pools"], cfg["first"], cfg["nodes"]), (pool_id, 0, 4000))
            self.assertEqual((identity(model), identity(opponent)), (expected, PARENT))
            self.assertEqual(held, ops)

    def test_models_and_screen(self):
        base, recipes = followup_variants()
        s46 = read("models/dev595/s46.txt", S46, SIZE + 4)
        s70 = read("models/dev595/s70.txt", S70, SIZE + 6)
        self.assertEqual(s70, s46 + [3, 0])
        self.assertEqual(identity(base), PARENT)
        self.assertEqual(list(recipes), [84, 85, 86, 87])
        self.assertEqual(
            FOLLOWUP_SIZES,
            dict(screen=256, anchor=64, retest=512, pre=256, confirm=256),
        )
        pools = {
            split: [dict(family_id=f"{split}{i}") for i in range(n)]
            for split, n in FOLLOWUP_SIZES.items()
        }
        seen = set()
        for i, (slot, (_, v)) in enumerate(recipes.items()):
            engine(v)
            self.assertEqual(v, s46 + [5 + i, 0])
            self.assertEqual(screen.pool_sha(slot), FOLLOWUP_SHA)
            tasks = screen.jobs(pools, slot, v, base)
            self.assertEqual(tasks[0][0], pools["screen"][64 * i])
            self.assertEqual(tasks[64][0], pools["anchor"][16 * i])
            self.assertTrue(all(t[2] == s70 for t in tasks[:64]))
            self.assertTrue(all(t[2] == base for t in tasks[64:]))
            seen.update(t[0]["family_id"] for t in tasks)
        self.assertEqual(len(seen), 320)

    def test_series_isolation(self):
        self.assertEqual(len({SHA, PROBE_SHA, FOLLOWUP_SHA}), 3)
        for slots in ([68, 84], [53, 85], [53, 68], []):
            with self.assertRaisesRegex(ValueError, "mixed opening pools"):
                screen.run(None, None, slots, False)
        with self.assertRaisesRegex(ValueError, "unknown candidate"):
            screen.run(
                None,
                None,
                [max(spec.slots.stop for spec in screen.SERIES.values())],
                False,
            )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "pools.json"
            path.write_bytes(b"{}")
            spec = screen.SERIES["followups"]._replace(sha=digest(path))
            with patch.dict(screen.SERIES, followups=spec):
                with patch.object(screen, "jobs", return_value=[]):
                    with self.assertRaises(FileNotFoundError) as missing:
                        screen.run(root, None, [84], False, replay=True)
                    self.assertEqual(
                        Path(missing.exception.filename).name, "pilot84.gz"
                    )
                with self.assertRaisesRegex(ValueError, "unexpected opening pool"):
                    challenge.run(root, None, 1, "pre")
                with self.assertRaises(FileNotFoundError) as missing:
                    challenge.run(root, None, 1, "pre", group="followups")
                self.assertEqual(
                    Path(missing.exception.filename).name, "refinements.json"
                )
                with self.assertRaisesRegex(ValueError, "incomplete screening"):
                    retest.plan(root, None, group="followups")

    def test_two_retest_blocks(self):
        scores = {
            i: dict(passed=True, screen=dict(score=0.60), anchor=dict(score=0.47))
            for i in FOLLOWUPS
        }
        scores[87]["anchor"]["score"] = 0.5
        blocks = retest.allocate(scores, group="followups")
        self.assertEqual(blocks, {87: 0, 84: 4})
        with self.assertRaises(ValueError):
            retest.allocate(scores, group="frontier")
        with self.assertRaises(ValueError):
            retest.allocate(scores, group="probes")
        del scores[86]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            retest.allocate(scores, group="followups")
        _, recipes = followup_variants()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, block in blocks.items():
                (root / f"pilot{i}.gz").touch()
                cfg = retest.config(root, i, *recipes[i], block=block)
                self.assertEqual((cfg["parent"], cfg["pools"]), (S70, FOLLOWUP_SHA))
                self.assertEqual(
                    (cfg["first"], cfg["count"], cfg["nodes"]), (64 * block, 256, 4000)
                )
