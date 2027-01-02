"""Independent S88–111 opening assignment and four 4k retest slots."""

import tempfile
import unittest
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from unittest.mock import patch

from bench.archive import digest, encoded
from hl.layout import EXTRA, METHODS, SIZE, V4
from learn.model import O, engine, identity
from tune import retest, screen
from tune.openings import FRONTIER_SHA, FRONTIER_SIZES, rebuild
from tune.recipes import (
    BALANCE,
    BONUS,
    CAPTURES,
    COMBINED,
    CONTEXT,
    ENDTEMPO,
    EXPOSURE,
    FORCING,
    FORKS,
    FRONTIER,
    HORIZON,
    PAIRED,
    PARENT,
    PHASE,
    PROTECT,
    QDEPTH,
    QFILTER,
    QREPLY,
    QTEMPO,
    RELABEL,
    RELABEL_WEIGHTS,
    RETREAT,
    ROOT_REDUCTION,
    S70,
    S156,
    S225,
    S244,
    S259,
    SCALE,
    SCOUT,
    TEMPO,
    V16,
    V18,
    WINDOW,
    WING,
    frontier_variants,
    read,
)


class Frontier(unittest.TestCase):
    def test_sparse_tempo(self):
        base, models = screen.SERIES["endtempo"].models()
        parent = read("models/dev595/s259.txt", S259, V16)
        self.assertEqual(identity(base), PARENT)
        self.assertEqual(retest.slate("endtempo"), (ENDTEMPO, (0,)))
        self.assertEqual(list(models), [309, 310])
        for slot, suffix in ((309, [0, 6, 8]), (310, [0, 6, 4])):
            self.assertEqual(models[slot][1], parent + suffix)
            self.assertEqual(screen.parent_sha(slot), S259)
            self.assertEqual(screen.primary(slot, base), parent)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [308, 309], False)

    def test_deeper_tempo_grid(self):
        base, models = screen.SERIES["qtempo"].models()
        parent = read("models/dev595/s259.txt", S259, V16)
        self.assertEqual(identity(base), PARENT)
        self.assertEqual(retest.slate("qtempo"), (QTEMPO, (0, 4)))
        self.assertEqual(list(models), list(range(301, 309)))
        self.assertEqual((parent[-1], parent[O["qdepth"]]), (24, 6))
        settings = [(20, 6), (20, 8), (24, 7), (24, 8), (28, 6), (28, 8), (32, 6), (32, 8)]
        for slot, (tempo, depth) in zip(QTEMPO, settings, strict=True):
            expected = parent.copy()
            expected[-1] = tempo
            expected[O["qdepth"]] = depth
            self.assertEqual(models[slot][1], expected)
            self.assertEqual(screen.parent_sha(slot), S259)
            self.assertEqual(screen.primary(slot, base), parent)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [300, 301], False)

    def test_switches_after_evasions(self):
        base, models = screen.SERIES["qreply"].models()
        parent = read("models/dev595/s259.txt", S259, V16)
        self.assertEqual(identity(base), PARENT)
        self.assertEqual(retest.slate("qreply"), (QREPLY, (0, 4)))
        self.assertEqual(list(models), list(range(295, 301)))
        self.assertEqual(parent[SIZE + 4 : SIZE + 7], [12, 0, 0])
        for slot in QREPLY:
            expected = parent.copy()
            offset, reduce = divmod(slot - 295, 2)
            expected[SIZE + 4] = 14 + offset
            expected[SIZE + 6] = reduce
            self.assertEqual(models[slot][1], expected)
            self.assertEqual(screen.parent_sha(slot), S259)
            self.assertEqual(screen.primary(slot, base), parent)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [294, 295], False)

    def test_exposure_changes_only_threat_weights(self):
        base, models = screen.SERIES["exposure"].models()
        parent = read("models/dev595/s259.txt", S259, V16)
        self.assertEqual(identity(base), PARENT)
        self.assertEqual(retest.slate("exposure"), (EXPOSURE, (0, 4)))
        self.assertEqual(list(models), list(range(287, 295)))
        elephant = {558: -36, 453: 16}
        advisor = {557: -24, 452: 1}
        horse = {554: -32, 449: 2}
        weights = [
            {558: -36}, {558: -48}, {453: 16}, {453: 24},
            elephant, elephant | advisor, elephant | horse, elephant | advisor | horse,
        ]
        for slot, changes in zip(EXPOSURE, weights, strict=True):
            expected = parent.copy()
            for index, value in changes.items():
                expected[EXTRA + index] = value
            self.assertEqual(models[slot][1], expected)
            self.assertEqual(screen.parent_sha(slot), S259)
            self.assertEqual(screen.primary(slot, base), parent)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [286, 287], False)

    def test_quiescence_filter_grid(self):
        spec = screen.SERIES["qfilter"]
        base, models = spec.models()
        parent = read("models/dev595/s259.txt", S259, V16)
        self.assertEqual(identity(base), PARENT)
        self.assertEqual(retest.slate("qfilter"), (QFILTER, (0, 4)))
        self.assertEqual(list(models), list(range(279, 287)))
        indices = [V4 + METHODS.index(k) for k in ("qreject", "qsafety", "qfutility")]
        indices.append(O["delta"])
        self.assertEqual([parent[i] for i in indices], [1, 0, 1, 50])
        for slot in QFILTER:
            mask = slot - 278 if slot < 286 else 1
            expected = parent.copy()
            for bit, index in enumerate(reversed(indices[:3])):
                expected[index] ^= (mask >> bit) & 1
            if slot == 286:
                expected[O["delta"]] = 0
            self.assertEqual(models[slot][1], expected)
            self.assertEqual(screen.parent_sha(slot), S259)
            self.assertEqual(screen.primary(slot, base), parent)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [278, 279], False)

    def test_root_reduction_grid(self):
        spec = screen.SERIES["rootreduction"]
        base, models = spec.models()
        parent = read("models/dev595/s259.txt", S259, V16)
        self.assertEqual(identity(base), PARENT)
        self.assertEqual(retest.slate("rootreduction"), (ROOT_REDUCTION, (0, 4)))
        self.assertEqual(list(models), list(range(271, 279)))
        self.assertEqual(parent[SIZE : SIZE + 2], [5, 3])
        settings = product((1, 3, 7, 10), (2, 3))
        for slot, (late, depth) in zip(ROOT_REDUCTION, settings, strict=True):
            expected = parent.copy()
            expected[SIZE : SIZE + 2] = late, depth
            self.assertEqual(models[slot][1], expected)
            self.assertEqual(screen.parent_sha(slot), S259)
            self.assertEqual(screen.primary(slot, base), parent)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [270, 271], False)

    def test_protect_pv_keeps_parent_search_settings(self):
        spec = screen.SERIES["protect"]
        base, models = spec.models()
        self.assertEqual(identity(base), PARENT)
        self.assertEqual(retest.slate("protect"), (PROTECT, (0,)))
        self.assertEqual(list(models), [270])
        self.assertEqual(screen.parent_sha(270), S259)
        parent = read("models/dev595/s259.txt", S259, V16)
        self.assertEqual(screen.primary(270, base), parent)
        index = V4 + METHODS.index("protectpv")
        self.assertEqual((parent[index], parent[O["pvs"]]), (0, 0))
        parent[index] = 1
        self.assertEqual(models[270], ("S259 protectpv=1", parent))
        self.assertNotEqual(screen.pool_sha(269), spec.sha)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [269, 270], False)

    def test_distinct_models_and_splits(self):
        # Padding older model formats to v18 is a no-op. Reject such duplicates.
        seen = set()
        for spec in screen.SERIES.values():
            _, models = spec.models()
            for _, v in models.values() if isinstance(models, dict) else models:
                engine(v)
                self.assertLessEqual(len(v), V18)
                key = identity(v + [0] * (V18 - len(v)))
                self.assertNotIn(key, seen)
                seen.add(key)
        final_slot = max(s.slots.stop for s in screen.SERIES.values())
        self.assertEqual(len(seen), final_slot)
        for flags in (dict(probes=True), dict(followups=True)):
            with self.assertRaisesRegex(ValueError, "mixed opening pools"):
                rebuild(None, frontier=True, **flags)

    @unittest.skipUnless(find_spec("numpy"), "training columns require NumPy")
    def test_relabel_offsets(self):
        from hl.layout import PRIOR, W
        from tune.relations import THREATS

        self.assertEqual(
            RELABEL_WEIGHTS,
            {W + j if j < PRIOR - W else EXTRA + j - (PRIOR - W) for j in THREATS},
        )

    @unittest.skipUnless(find_spec("numpy"), "training columns require NumPy")
    def test_residual_steps_and_offsets(self):
        from hl.layout import PRIOR, W
        from tune.relabel import RESIDUAL_PROFILES

        base, models = screen.residual_variants()
        parent = screen.primary(229, base)
        for slot, (label, v) in models.items():
            origin, name, _, step = label.split()
            self.assertEqual(origin, "S225")
            self.assertEqual(
                (name, float(step)),
                (
                    ("res_contact", "res_tactical", "res_square")[(slot - 229) // 3],
                    (1, 0.5, 1.5)[(slot - 229) % 3],
                ),
            )
            path = Path(f"models/dev595/{name}.txt")
            fitted = list(map(int, path.read_text().split()))
            allowed = {
                W + j if j < PRIOR - W else EXTRA + j - (PRIOR - W)
                for j in RESIDUAL_PROFILES[name][0]
            }
            for i, (a, b, w) in enumerate(zip(parent, fitted, v, strict=True)):
                if i not in allowed:
                    self.assertEqual(b, a)
                self.assertEqual(w, a + round(float(step) * (b - a)))

    def test_tempo_candidates(self):
        spec = screen.SERIES["tempo"]
        base, models = spec.models()
        self.assertEqual(identity(base), PARENT)
        self.assertEqual(list(models), list(range(237, 245)))
        self.assertEqual(retest.slate("tempo"), (TEMPO, (0, 4)))
        self.assertNotEqual(spec.sha, screen.pool_sha(236))
        parent = read("models/dev595/s225.txt", S225, SIZE + 8 + 588 + 225 + 1)
        for i, bonus in enumerate((2, 4, 6, 7, 8, 10, 12, 16), 237):
            label, v = models[i]
            self.assertEqual(label, f"S225 tempo={bonus}")
            self.assertEqual(v, parent + [0] * 268 + [bonus])
            self.assertEqual(screen.primary(i, base), parent)
            self.assertEqual(screen.parent_sha(i), S225)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [236, 237], False)

    def test_larger_tempo_candidates(self):
        spec = screen.SERIES["bonus"]
        base, models = spec.models()
        self.assertEqual(identity(base), PARENT)
        self.assertEqual(list(models), list(range(245, 253)))
        self.assertEqual(retest.slate("bonus"), (BONUS, (0, 4)))
        self.assertNotEqual(spec.sha, screen.pool_sha(244))
        parent = read("models/dev595/s244.txt", S244, V16)
        self.assertEqual(parent, screen.tempo_variants()[1][244][1])
        for i, bonus in enumerate((18, 20, 22, 24, 28, 32, 40, 48), 245):
            label, v = models[i]
            self.assertEqual(label, f"S244 tempo={bonus}")
            self.assertEqual(v, parent[:-1] + [bonus])
            self.assertEqual(screen.primary(i, base), parent)
            self.assertEqual(screen.parent_sha(i), S244)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [244, 245], False)

    def test_tempo_with_deeper_captures(self):
        spec = screen.SERIES["qdepth"]
        base, models = spec.models()
        self.assertEqual(identity(base), PARENT)
        self.assertEqual(list(models), list(range(253, 261)))
        self.assertEqual(retest.slate("qdepth"), (QDEPTH, (0, 4)))
        self.assertNotIn(spec.sha, (screen.pool_sha(244), screen.pool_sha(252)))
        parent = read("models/dev595/s225.txt", S225, SIZE + 8 + 588 + 225 + 1)
        fixed = {
            16: screen.tempo_variants()[1][244][1],
            24: screen.bonus_variants()[1][248][1],
        }
        settings = product((16, 24), (5, 6), (1, 2))
        for i, (bonus, depth, count) in zip(QDEPTH, settings, strict=True):
            label, v = models[i]
            self.assertEqual(label, f"S225 tempo={bonus} qdepth={depth} qcount={count}")
            control = fixed[bonus].copy()
            control[O["qdepth"]], control[SIZE + 3] = depth, count
            self.assertEqual(v, control)
            self.assertEqual(screen.primary(i, base), parent)
            self.assertEqual(screen.parent_sha(i), S225)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [252, 253], False)

    def test_capture_history_and_fork_checks(self):
        spec = screen.SERIES["captures"]
        base, models = spec.models()
        parent = read("models/dev595/s259.txt", S259, V16)
        self.assertEqual(parent, screen.qdepth_variants()[1][259][1])
        self.assertEqual(retest.slate("captures"), (CAPTURES, (0, 4)))
        self.assertEqual(list(models), list(range(261, 269)))
        settings = list(product((12, 13), (0, 1), (0, 1), (1,)))[1:]
        settings.append((13, 0, 0, 2))
        for i, (probe, reduce, history, count) in zip(CAPTURES, settings, strict=True):
            expected = parent.copy()
            expected[SIZE + 3] = count
            expected[SIZE + 4] = probe
            expected[SIZE + 6] = reduce
            expected[V4 + METHODS.index("capturehistory")] = history
            self.assertEqual(models[i][1], expected)
            self.assertEqual(screen.parent_sha(i), S259)
            self.assertEqual(screen.primary(i, base), parent)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [260, 261], False)

    def test_frozen_relabel_winner(self):
        saved = read("models/dev595/s225.txt", S225, SIZE + 8 + 588 + 225 + 1)
        self.assertEqual(saved, screen.relabel_variants()[1][225][1])

    def test_relabel_candidates(self):
        spec = screen.SERIES["relabel"]
        base, models = spec.models()
        self.assertEqual(list(models), list(range(221, 229)))
        self.assertEqual(retest.slate("relabel"), (RELABEL, (0, 4)))
        self.assertEqual(spec.sizes, screen.SERIES["wing"].sizes)
        self.assertNotEqual(spec.sha, screen.SERIES["wing"].sha)
        self.assertEqual(identity(base), PARENT)
        control = read("models/dev595/s156.txt", S156, SIZE + 8 + 588 + 225 + 1)
        for first, name in ((221, "root_huber"), (225, "root_clip")):
            path = Path(f"models/dev595/{name}.txt")
            fitted = list(map(int, path.read_text().split()))
            self.assertEqual(models[first][1], fitted)
            for slot, k in enumerate((1, 0.5, 0.25, 1.5), first):
                label, v = models[slot]
                self.assertEqual(label, f"S156 {name} x {k}")
                self.assertEqual(screen.primary(slot, base), control)
                self.assertEqual(screen.parent_sha(slot), S156)
                for i, (a, b, w) in enumerate(zip(control, fitted, v, strict=True)):
                    delta = round(k * (b - a)) if i in RELABEL_WEIGHTS else 0
                    self.assertEqual(w, a + delta)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [220, 221], False)

        def changed(path, *args):
            v = read(path, *args)
            if Path(path).stem == "root_clip":
                v[SIZE + 7] += 1
            return v

        with patch("tune.recipes.read", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "outside THREATS in root_clip"):
                spec.models()

    def test_wing_candidates(self):
        spec = screen.SERIES["wing"]
        base, models = spec.models()
        self.assertEqual(list(models), list(range(213, 221)))
        self.assertEqual(retest.slate("wing"), (WING, (0, 4)))
        self.assertEqual(spec.sizes, screen.SERIES["retreat"].sizes)
        self.assertNotEqual(spec.sha, screen.SERIES["retreat"].sha)
        self.assertEqual(identity(base), PARENT)
        control = read("models/dev595/s156.txt", S156, SIZE + 8 + 588 + 225 + 1)
        _, paired = screen.paired_variants()
        _, phase = screen.phase_variants()
        sources = {156: control, 174: paired[174][1], 182: phase[182][1]}
        fitted = list(map(int, Path("models/dev595/wing.txt").read_text().split()))
        self.assertEqual(models[213][1], fitted)
        steps = (1, 0.5, 1.5, 2, 1, 1.5, 1, 1)
        for slot, step in zip(WING, steps, strict=True):
            source = {219: 174, 220: 182}.get(slot, 156)
            name = "advisor" if slot in (217, 218) else "wing"
            label, v = models[slot]
            self.assertEqual(label, f"S{source} {name} x {step}")
            self.assertEqual(screen.primary(slot, base), control)
            self.assertEqual(screen.parent_sha(slot), S156)
            prefix = sources[source]
            self.assertEqual(v[:-16], prefix + [0] * (len(control) + 252 - len(prefix)))
            table = [round(step * x) for x in fitted[-16:]]
            if name == "advisor":
                table[8:] = [0] * 8
            self.assertEqual(v[-16:], table)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [212, 213], False)
        phase[182][1].pop()
        with patch("tune.recipes.phase_variants", return_value=(base, phase)):
            with self.assertRaisesRegex(ValueError, "source length for S182"):
                spec.models()

    def test_retreat_candidates(self):
        spec = screen.SERIES["retreat"]
        base, models = spec.models()
        self.assertEqual(list(models), list(range(205, 213)))
        self.assertEqual(retest.slate("retreat"), (RETREAT, (0, 4)))
        self.assertEqual(spec.sizes, screen.SERIES["scout"].sizes)
        self.assertNotEqual(spec.sha, screen.SERIES["scout"].sha)
        self.assertEqual(identity(base), PARENT)
        control = read("models/dev595/s156.txt", S156, SIZE + 8 + 588 + 225 + 1)
        _, phase = screen.phase_variants()
        sources = {
            156: control,
            165: screen.fork_variants()[1][165][1],
            174: screen.paired_variants()[1][174][1],
            182: phase[182][1],
        }
        for slot, (label, v) in models.items():
            i, j = divmod(slot - 205, 2)
            source = (156, 165, 174, 182)[i]
            expected = sources[source].copy()
            self.assertEqual(expected[SIZE + 7], 0)
            expected[SIZE + 7] = j + 2
            self.assertEqual(label, f"S{source} escape={j + 2}")
            self.assertEqual(v, expected)
            self.assertEqual(screen.primary(slot, base), control)
            self.assertEqual(screen.parent_sha(slot), S156)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [204, 205], False)
        phase[182][1][SIZE + 7] = 1
        with patch("tune.recipes.phase_variants", return_value=(base, phase)):
            with self.assertRaisesRegex(ValueError, "QuietCount=0 for S182"):
                spec.models()

    def test_scout_candidates(self):
        spec = screen.SERIES["scout"]
        base, models = spec.models()
        self.assertEqual(list(models), list(range(197, 205)))
        self.assertEqual(retest.slate("scout"), (SCOUT, (0, 4)))
        self.assertEqual(spec.sizes, screen.SERIES["combined"].sizes)
        self.assertNotEqual(spec.sha, screen.SERIES["combined"].sha)
        self.assertEqual(identity(base), PARENT)
        control = read("models/dev595/s156.txt", S156, SIZE + 8 + 588 + 225 + 1)
        options = ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 2), (3, 0), (3, 2))
        for slot, (scout, guard) in zip(SCOUT, options, strict=True):
            label, v = models[slot]
            self.assertEqual(label, f"S156 scout={scout} guard={guard}")
            self.assertEqual(v, control + [0] * 250 + [scout, guard])
            self.assertEqual(screen.primary(slot, base), control)
            self.assertEqual(screen.parent_sha(slot), S156)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [196, 197], False)

    def test_combined_candidates(self):
        spec = screen.SERIES["combined"]
        base, models = spec.models()
        self.assertEqual(list(models), list(range(189, 197)))
        self.assertEqual(retest.slate("combined"), (COMBINED, (0, 4)))
        self.assertEqual(sum(spec.sizes.values()), 1664)
        self.assertEqual(identity(base), PARENT)
        control = read("models/dev595/s156.txt", S156, SIZE + 8 + 588 + 225 + 1)
        _, paired = screen.paired_variants()
        _, phase = screen.phase_variants()
        for slot, (label, v) in models.items():
            i, j = divmod(slot - 189, 2)
            a, b = (174, 175, 178, 180)[i], 181 + j
            self.assertEqual(label, f"S{a} + S{b}")
            self.assertEqual(screen.primary(slot, base), control)
            self.assertEqual(screen.parent_sha(slot), S156)
            self.assertEqual(v, paired[a][1] + [0] * 75 + phase[b][1][-175:])
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [188, 189], False)

        paired[174][1][-1] = 0  # The paired fit must preserve the root probe.
        with patch("tune.recipes.paired_variants", return_value=(base, paired)):
            with self.assertRaisesRegex(ValueError, "paired parent"):
                spec.models()
        phase[182][1][-176] = 1  # The combination must leave v12 scaling off.
        with patch("tune.recipes.phase_variants", return_value=(base, phase)):
            with self.assertRaisesRegex(ValueError, "phase parent or scale"):
                spec.models()

    def test_phase_candidates(self):
        spec = screen.SERIES["phase"]
        base, models = spec.models()
        self.assertEqual(list(models), list(PHASE))
        self.assertEqual(retest.slate("phase"), (PHASE, (0, 4)))
        self.assertEqual(sum(spec.sizes.values()), 1664)
        control = read("models/dev595/s156.txt", S156, SIZE + 8 + 588 + 225 + 1)
        half_scale = screen.scale_variants()[1][158][1]
        table = models[181][1][-175:]
        for i, k in zip(PHASE, (1, 0.5, 0.25, 0.75, 1, 0.5, 1, 0.5), strict=True):
            model = models[i][1]
            self.assertEqual(screen.primary(i, base), control)
            self.assertEqual(screen.parent_sha(i), S156)
            self.assertEqual(model[:-175], half_scale if i >= 187 else control + [0] * 75)
            for j, value in enumerate(model[-175:]):
                sparse = j // 35 <= 2 and j // 7 % 5 <= 2
                keep = i not in (185, 186) or sparse
                self.assertEqual(value, round(k * table[j]) if keep else 0)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [180, 181], False)

    def test_paired_candidates(self):
        from hl.layout import EXTRA, PRIOR, SOURCE, W

        spec = screen.SERIES["paired"]
        base, models = spec.models()
        self.assertEqual(list(models), list(PAIRED))
        self.assertEqual(retest.slate("paired"), (PAIRED, (0, 4)))
        self.assertEqual(sum(spec.sizes.values()), 1664)
        control = read("models/dev595/s156.txt", S156, SIZE + 8 + 588 + 225 + 1)
        for slot, (_, v) in models.items():
            self.assertEqual(screen.primary(slot, base), control)
            self.assertEqual(screen.parent_sha(slot), S156)
            self.assertEqual(v[:W], control[:W])
            self.assertEqual(v[W + 350 : W + 356], control[W + 350 : W + 356])
            self.assertEqual(v[PRIOR:EXTRA], control[PRIOR:EXTRA])
            self.assertEqual(v[SOURCE:], control[SOURCE:])
            step = (slot - PAIRED.start) % 3
            full = models[slot - step][1]
            for a, b, weight in zip(control, full, v, strict=True):
                self.assertEqual(weight, a + round((b - a) / 2**step))
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [172, 173], False)

    def test_fork_candidates(self):
        spec = screen.SERIES["forks"]
        base, models = spec.models()
        self.assertEqual(list(models), list(FORKS))
        self.assertEqual(retest.slate("forks"), (FORKS, (0, 4)))
        self.assertEqual(sum(spec.sizes.values()), 1664)
        control = read("models/dev595/s156.txt", S156, SIZE + 8 + 588 + 225 + 1)
        scaled = screen.scale_variants()[1][157][1]
        for slot, (_, v) in models.items():
            self.assertEqual(screen.primary(slot, base), control)
            self.assertEqual(screen.parent_sha(slot), S156)
            expected = (scaled if slot >= 171 else control).copy()
            if slot in (167, 168):
                expected[0] = 5
            if slot in (169, 170):
                expected[SIZE + 2] = 8
            expected[SIZE + 3] = 1 if slot % 2 else 2
            expected[SIZE + 4] = 13
            self.assertEqual(v, expected)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [164, 165], False)

    def test_scale_candidates(self):
        spec = screen.SERIES["scale"]
        base, models = spec.models()
        self.assertEqual(list(models), list(SCALE))
        self.assertEqual(retest.slate("scale"), (SCALE, (0, 4)))
        self.assertEqual(sum(spec.sizes.values()), 1664)
        control = read("models/dev595/s156.txt", S156, SIZE + 8 + 588 + 225 + 1)
        table = models[157][1][-75:]
        for slot, (_, v) in models.items():
            self.assertEqual(screen.primary(slot, base), control)
            self.assertEqual(screen.parent_sha(slot), S156)
            self.assertEqual(v[:-75], control)
        for slot, k in zip(range(158, 161), (0.5, 0.25, 0.75), strict=True):
            self.assertEqual(models[slot][1][-75:], [round(k * x) for x in table])
        self.assertEqual(models[161][1][-75:], [min(x, 0) for x in table])
        for i, x in enumerate(models[162][1][-75:]):
            a, b = divmod(i // 3, 5)
            self.assertEqual(x, table[i] if max(a, b) <= 2 else 0)
        self.assertEqual(models[163][1][-75:], [round(x / 2) for x in models[164][1][-75:]])
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [156, 157], False)

    def test_window_candidates(self):
        spec = screen.SERIES["window"]
        base, models = spec.models()
        self.assertEqual(list(models), list(WINDOW))
        self.assertEqual(retest.slate("window"), (WINDOW, (0, 4, 8)))
        self.assertEqual(sum(spec.sizes.values()), 2240)
        control = read("models/dev595/s70.txt", S70, SIZE + 6)
        earlier = screen.context_variants()[1] | screen.balance_variants()[1]
        for i, source in zip((145, 148, 151, 154), (70, 135, 134, 142), strict=True):
            old = control if source == 70 else earlier[source][1]
            root, fork, both = (models[j][1] for j in range(i, i + 3))
            self.assertEqual(root[:len(old)], old)
            self.assertEqual(root[len(old):], [0] * (SIZE + 8 + 588 + 225 - len(old)) + [1])
            self.assertEqual(fork, old[:SIZE + 4] + [12] + old[SIZE + 5:])
            self.assertEqual(both, root[:SIZE + 4] + [12] + root[SIZE + 5:])
        for slot in WINDOW:
            self.assertEqual(screen.primary(slot, base), control)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [144, 145], False)

    def test_frozen_window_winner(self):
        saved = read("models/dev595/s156.txt", S156, SIZE + 8 + 588 + 225 + 1)
        self.assertEqual(saved, screen.window_variants()[1][156][1])
        self.assertEqual((saved[SIZE + 4], saved[-1]), (12, 1))

    def test_balance_candidates(self):
        spec = screen.SERIES["balance"]
        base, models = spec.models()
        self.assertEqual(list(models), list(BALANCE))
        self.assertEqual(retest.slate("balance"), (BALANCE, (0, 4)))
        self.assertEqual(sum(spec.sizes.values()), 1664)
        control = read("models/dev595/s70.txt", S70, SIZE + 6)
        table = models[137][1][-225:]
        half = [round(x / 2) for x in table]
        for slot in range(137, 141):
            v = models[slot][1]
            self.assertEqual(v[:-225], control + [0] * 590)
            self.assertEqual(screen.primary(slot, base), control)
        self.assertEqual(models[138][1][-225:], half)
        old = screen.context_variants()[1]
        for slot in range(141, 145):
            v, source = models[slot][1], old[slot - 8][1]
            self.assertEqual(v[: len(source)], source)
            self.assertFalse(any(v[len(source) : -225]))
            self.assertEqual(v[-225:], half)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [136, 137], False)

    def test_context_candidates(self):
        spec = screen.SERIES["context"]
        base, models = spec.models()
        self.assertEqual(list(models), list(CONTEXT))
        self.assertEqual(retest.slate("context"), (CONTEXT, (0, 4, 8, 12)))
        self.assertEqual(sum(spec.sizes.values()), 2816)
        control = read("models/dev595/s70.txt", S70, SIZE + 6)
        soft = models[122][1]
        self.assertEqual(models[125][1], soft[:-392] + [0] * 392)
        self.assertEqual(models[126][1], soft[: SIZE + 8] + [0] * 196 + soft[-392:])
        self.assertEqual(models[130][1], control + soft[SIZE + 6:])
        for i, source in ((135, control), (136, soft)):
            expected = source.copy()
            expected[SIZE + 3] = 2
            self.assertEqual(models[i][1], expected)
        for i in (132, 133, 134):
            self.assertEqual(models[i][1][SIZE:], control[SIZE:])
        pools = {
            k: [dict(family_id=f"{k}-{i}") for i in range(spec.sizes[k])]
            for k in ("screen", "anchor")
        }
        used = set()
        for slot, (_, v) in models.items():
            tasks = screen.jobs(pools, slot, v, base)
            self.assertTrue(all(t[2] == control for t in tasks[:64]))
            self.assertTrue(all(t[2] == base for t in tasks[64:]))
            used.update(t[0]["family_id"] for t in tasks)
        self.assertEqual(len(used), 1280)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [120, 121], False)

    def test_limit_horizon(self):
        spec = screen.SERIES["horizon"]
        _, models = spec.models()
        self.assertEqual(list(models), [120])
        self.assertEqual(retest.slate("horizon"), (HORIZON, (0,)))
        self.assertEqual(sum(spec.sizes.values()), 848)
        control = read("models/dev595/s70.txt", S70, SIZE + 6)
        self.assertEqual(models[120][1], control[:-2] + [11, 0])
        self.assertEqual(screen.parent_sha(120), S70)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [119, 120], False)

    def test_forcing_pairs(self):
        from tune.recipes import forcing_variants

        base, models = forcing_variants()
        spec = screen.SERIES["forcing"]
        self.assertEqual(list(models), list(FORCING))
        self.assertEqual(retest.slate("forcing"), (FORCING, (0, 4)))
        self.assertEqual(sum(spec.sizes.values()), 1664)
        control = read("models/dev595/s70.txt", S70, SIZE + 6)
        pools = {
            k: [dict(family_id=f"{k}-{i}") for i in range(spec.sizes[k])]
            for k in ("screen", "anchor")
        }
        used = set()
        for slot, (_, v) in models.items():
            self.assertEqual(v[SIZE + 4], 9 + slot % 2)
            self.assertEqual(v[: SIZE + 4], models[slot ^ 1][1][: SIZE + 4])
            tasks = screen.jobs(pools, slot, v, base)
            self.assertTrue(all(t[2] == control for t in tasks[:64]))
            self.assertTrue(all(t[2] == base for t in tasks[64:]))
            used.update(t[0]["family_id"] for t in tasks)
        self.assertEqual(len(used), 640)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [111, 112], False)

    def test_slots_and_opponents(self):
        base, recipes = frontier_variants()
        control = read("models/dev595/s70.txt", S70, SIZE + 6)
        self.assertEqual(identity(base), PARENT)
        self.assertEqual(sorted(recipes), list(range(88, 112)))
        self.assertEqual(
            len({s.sha for s in screen.SERIES.values()}), len(screen.SERIES)
        )
        pools = {
            k: [dict(family_id=f"{k}-{i}") for i in range(FRONTIER_SIZES[k])]
            for k in ("screen", "anchor")
        }
        seen = set()
        for i, slot in enumerate(FRONTIER):
            tasks = screen.jobs(pools, slot, recipes[slot][1], base)
            self.assertEqual(screen.pool_sha(slot), FRONTIER_SHA)
            self.assertEqual(tasks[0][0], pools["screen"][i * 64])
            self.assertEqual(tasks[64][0], pools["anchor"][i * 16])
            self.assertTrue(all(t[2] == control for t in tasks[:64]))
            self.assertTrue(all(t[2] == base for t in tasks[64:]))
            seen.update(t[0]["family_id"] for t in tasks)
        self.assertEqual(len(seen), 24 * 80)
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [87, 88], False)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "pools.json"
            path.write_bytes(encoded(pools))
            spec = screen.SERIES["frontier"]._replace(sha=digest(path))
            with patch.dict(screen.SERIES, frontier=spec), patch.object(
                screen, "engine"
            ):
                with self.assertRaisesRegex(FileNotFoundError, "pilot111.gz"):
                    screen.run(root, None, [111], False, replay=True)
                with self.assertRaisesRegex(ValueError, "unexpected opening pool"):
                    screen.load_series(root, "followups")
                with self.assertRaisesRegex(ValueError, "incomplete screening"):
                    retest.plan(root, None, group="frontier")

    def test_complete_ranking_and_boundaries(self):
        scores = {
            i: dict(passed=True, screen=dict(score=0.6), anchor=dict(score=0.5))
            for i in FRONTIER
        }
        scores[111]["screen"]["score"] = 0.625
        scores[102]["anchor"]["score"] = 0.5625
        blocks = retest.allocate(scores, group="frontier")
        self.assertEqual(blocks, {111: 0, 102: 4, 88: 8, 89: 12})
        self.assertEqual(
            (max(blocks.values()) * 64) + retest.COUNT, FRONTIER_SIZES["retest"]
        )
        del scores[100]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            retest.allocate(scores, group="frontier")
        scores[87] = dict(passed=False)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            retest.allocate(scores, group="frontier")
        _, models = frontier_variants()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for slot, block in blocks.items():
                (root / f"pilot{slot}.gz").touch()
                cfg = retest.config(root, slot, *models[slot], block=block)
                self.assertEqual((cfg["parent"], cfg["pools"]), (S70, FRONTIER_SHA))
                self.assertEqual(cfg["first"], block * 64)
