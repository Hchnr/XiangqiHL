"""Family splits, fixed-budget root choices and deeper reference searches."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch


@unittest.skipUnless(find_spec("numpy"), "requires NumPy")
class Relabel(unittest.TestCase):
    def test_draw(self):
        from tune.relabel import draw

        openings = [dict(family_id=str(i), moves=[i]) for i in range(4096)]
        records = [
            dict(
                index=i,
                family=str(i),
                moves=list(range(16)),
                labels=[(j, "phase") for j in range(1, 16, 2)] + [(0, "extra")],
            )
            for i in range(256)
        ]
        with patch("tune.relabel.training_shards", return_value=[(0, records)]):
            rows = list(draw([(None, openings)]))
            self.assertEqual(rows, list(draw([(None, openings)])))
            self.assertEqual(sorted(h[0] for _, h in rows), list(range(256)))
            for name, history in rows:
                ix = history[0]
                self.assertEqual(
                    name, ("held", "validation", "training")[min(2, ix % 8)]
                )
            for i in range(0, len(rows), 8):
                self.assertEqual(
                    [len(h) for _, h in rows[i : i + 8]], list(range(2, 17, 2))
                )
            # A pair samples opposite halves of the same game. The held
            # cohort still has one root per family for its standard errors.
            paired = list(draw([(None, openings)], paired=True))
            expected = []
            for split, h in rows:
                slot = (len(h) - 2) // 2
                for d in ((4,) if split == "held" else (2, 6)):
                    n = 2 * ((slot + d) % 8) + 1
                    expected.append((split, [h[0], *range(n)]))
            self.assertEqual(paired, expected)
            records[1]["labels"] = [(3, "phase")]
            records[2].update(moves=[], labels=[])
            short = list(draw([(None, openings)], paired=True))
            self.assertEqual(
                sorted((h[0], h[1:]) for _, h in short if h[0] in (1, 2)),
                [(1, [0, 1, 2]), (2, [])],
            )
            records[0]["family"] = "other"
            with self.assertRaises(AssertionError):
                list(draw([(None, openings)]))

    def test_colour_and_scores(self):
        from multiprocessing.dummy import Pool
        from tune.relabel import samples

        with Pool(1) as pool:
            m, x = samples(pool, [[], ["b0c2"], ["b2e2", "h9g7"]])
        self.assertEqual(
            m.tolist(), [[103, 96, 65, 65], [0, -22, 6, 0], [58, 85, 100, 34]]
        )
        self.assertEqual(x.shape, (3, 1017))

    def test_s225_reference(self):
        from multiprocessing.dummy import Pool
        from tune.relabel import evaluate, parent, reference_model, samples

        histories = [[], ["b0c2"], ["b2e2", "h9g7"]]
        with Pool(1) as pool:
            m, x = samples(pool, histories, reference="S225")
            self.assertEqual(
                m.tolist(), [[82, 89, 59, 59], [6, -48, 14, -41], [66, 63, 109, 83]]
            )
            self.assertEqual(x.shape, (3, 1017))
            for wrong in ({"S225": parent()}, {"S156": parent()}, {}):
                with self.assertRaisesRegex(ValueError, "frozen S225"):
                    evaluate(pool, wrong, histories, reference="S225")
            models = {"S225": reference_model("S225"), "same": reference_model("S225")}
            report = evaluate(pool, models, histories, reference="S225")
            self.assertEqual(report["reference_moves"], 0)
            self.assertEqual(report["models"]["same"]["changed"], 0)

    def test_validation_keeps_unchanged_and_missing(self):
        from tune.relabel import _move_stats

        rows = [
            (["a", "a"], {}),
            (["a", "b"], {"a": 1000, "b": 1400}),
            (["a", "b"], {"a": 90, "b": 0}),
            (["b", "a"], {"a": 9, "b": None}),
            (["b", "a"], {"a": 7, "b": 7}),
        ]
        stats = _move_stats(rows, 1)
        self.assertEqual(
            [stats[k] for k in ("changed", "incomplete", "w", "d", "l")],
            [4, 1, 1, 1, 1],
        )
        self.assertEqual((stats["mean"], stats["net90"]), (22, 0))
        self.assertEqual((stats["worst_mean"], stats["best_mean"]), (-18, 62))

    def test_baseline_changes_comparisons_only(self):
        from multiprocessing.dummy import Pool
        from tune.recipes import tempo_variants
        from tune.relabel import evaluate, reference_model

        trials = tempo_variants()[1]
        models = {
            "S225": reference_model("S225"),
            "S243": trials[243][1],
            "S244": trials[244][1],
        }
        # On the second root the deep scorer's own move is unresolved.
        # The two other moves can still be compared to one another.
        rows = [
            (["a", "b", "b"], {"a": 15, "b": 30}),
            (["a", "b", "c"], {"a": None, "b": 50, "c": -50}),
            (["a", "a", "b"], {"a": 10, "b": None}),
            (["a", "a", "a"], {}),
        ]
        with (
            Pool(1) as pool,
            patch("tune.relabel._validate_block", return_value=rows) as run,
        ):
            args = (pool, models, [[] for _ in rows])
            with self.assertRaisesRegex(ValueError, "missing baseline"):
                evaluate(*args, reference="S225", baseline="absent")
            run.assert_not_called()
            original = evaluate(*args, reference="S225")
            self.assertNotIn("baseline", original)
            self.assertEqual(original, evaluate(*args, reference="S225", baseline="S225"))
            report = evaluate(*args, reference="S225", baseline="S244")
            self.assertEqual(run.call_count, 3)
            self.assertEqual(run.call_args_list, [run.call_args] * 3)
        self.assertEqual((report["reference"], report["baseline"]), ("S225", "S244"))
        self.assertEqual((report["reference_moves"], report["incomplete_moves"]), (7, 2))
        self.assertEqual(report["models"]["S244"]["changed"], 0)
        self.assertEqual(report["models"]["S225"]["incomplete"], 2)
        r = report["models"]["S243"]
        self.assertEqual((r["changed"], r["incomplete"], r["net90"]), (2, 1, 1))
        self.assertEqual((r["mean"], r["worst_mean"], r["best_mean"]), (25, -25, 75))

    def test_fit_freezes_material_and_is_antisymmetric(self):
        import numpy as np
        from hl.layout import W
        from tune.relabel import PROFILES, fit, parent

        base = parent()
        m = np.tile([150, -150, 20, -20], (24, 1))
        x = np.zeros((len(m), 1017), dtype=np.int16)
        x[:, 372], x[::2, 350], x[:, 364] = 2, 1, 3
        for profile in PROFILES:
            v = fit(base, m, x, profile)
            self.assertEqual(
                [i for i, (u, w) in enumerate(zip(base, v, strict=True)) if u != w],
                [W + 372],
            )
            self.assertEqual(fit(base, m[:, [1, 0, 3, 2]], -x, profile), v)
            self.assertLessEqual(abs(v[W + 372] - base[W + 372]), 36)

    def test_s225_corrections_are_constrained(self):
        import numpy as np
        from hl.layout import EXTRA, W
        from tune.relabel import RESIDUAL_PROFILES, fit, reference_model

        base = reference_model("S225")
        # Test an ordinary square, basic material, contact, target flags and
        # pawn advance independently. Saturated gaps must clip before subtraction.
        x = np.zeros((5, 1017), dtype=np.int16)
        x[range(5), [10, 350, 377 + 399, 377 + 546, 377 + 611]] = 1
        meta = np.tile([400, -100, 90, -90], (5, 1))
        expected = {
            "res_contact": {EXTRA + 399: 19},
            "res_tactical": {EXTRA + j: 15 for j in (399, 546, 611)},
            "res_square": {W + 10: 20},
        }
        self.assertEqual(RESIDUAL_PROFILES.keys(), expected.keys())
        for name, changes in expected.items():
            v = fit(base, meta, x, name)
            self.assertEqual(
                {i: a - b for i, (a, b) in enumerate(zip(v, base, strict=True)) if a != b},
                changes,
            )
            self.assertEqual(fit(base, meta[:, [1, 0, 3, 2]], -x, name), v)

    def test_unique_reference_moves_and_cold_search(self):
        from unittest.mock import Mock, call
        from tune.relabel import _validate_block

        first, second, third = Mock(), Mock(), Mock()

        def line(move, score=0, depth=5, exact=True):
            return dict(depth=depth, nodes=4000, lines=[(score, [move], exact)])

        first.run.side_effect = [
            line("b2e2", exact=False),
            line("b2e2", 5, 7),
            line("h2e2", -30, 7),
            line("b2e2"),
        ]
        for candidate in (second, third):
            candidate.run.side_effect = [line("h2e2"), line("b2e2")]
        with patch("tune.relabel.engine", side_effect=[first, second, third]):
            rows = _validate_block(([[], [], []], [[], []]))
        self.assertEqual(rows[0], (["b2e2", "h2e2", "h2e2"], {"b2e2": 5, "h2e2": -30}))
        self.assertEqual(rows[1], (["b2e2"] * 3, {}))
        for player, n in ((first, 4), (second, 2), (third, 2)):
            self.assertEqual(player.clear.call_count, n)
            self.assertEqual(player.run.call_count, n)
            self.assertEqual(player.method_calls[::2], [call.clear()] * n)
        self.assertEqual(
            first.run.call_args_list[2].kwargs, dict(nodes=96000, depth=7, force="h2e2")
        )

    def test_s259_black_root_with_opposite_leaf_parity(self):
        from hl.layout import EXTRA, PRIOR, SOURCE, W
        from learn.model import engine
        from tune.relabel import probe, reference_model

        base = reference_model("S259")
        history = "b0c2 b9c7 h0g2 h9g7 a3a4".split()
        scores, delta, adjustment = probe(engine(base), base, history)
        # The first line ends with Black to move, the second with Red.
        # Both have matched balance indices. Each tempo is root-relative.
        self.assertEqual(adjustment, 24 - (-24))
        weights = base[W:PRIOR] + base[EXTRA:SOURCE]
        self.assertEqual(int(delta @ weights) + adjustment, scores[2] - scores[3])

    def test_held_budget_only_changes_move_selection(self):
        from multiprocessing.dummy import Pool
        from unittest.mock import Mock
        from tune.relabel import evaluate, reference_model

        models = {"S225": reference_model("S225"), "trial": []}
        ref, trial = Mock(), Mock()
        ref.run.side_effect = [
            dict(nodes=32000, depth=6, lines=[(0, ["b2e2"], False)]),
            dict(nodes=1234, depth=7, lines=[(15, ["b2e2"], True)]),
            dict(nodes=3456, depth=7, lines=[(18, ["h2e2"], True)]),
        ]
        trial.run.return_value = dict(nodes=32000, depth=6, lines=[(0, ["h2e2"], True)])
        with Pool(1) as pool, patch("tune.relabel.engine", side_effect=[ref, trial]):
            for invalid in (0, -1, 1.5, True):
                with self.assertRaisesRegex(ValueError, "root node budget"):
                    evaluate(pool, models, [[]], reference="S225", root_nodes=invalid)
            report = evaluate(pool, models, [[]], reference="S225", root_nodes=32000)
        self.assertEqual(report["root_nodes"], 32000)
        self.assertEqual(report["models"]["trial"]["mean"], 3)
        for player in (ref, trial):
            self.assertEqual(player.run.call_args_list[0].kwargs["nodes"], 32000)
        for call in ref.run.call_args_list[1:]:
            self.assertEqual((call.kwargs["nodes"], call.kwargs["depth"]), (96000, 7))

    def test_root_reference_uses_the_full_history(self):
        import xq_native as xq
        from learn.model import engine
        from tune.recipes import relabel_variants
        from tune.relabel import _validate_block, parent

        # Two training cases, HL600 index 1540 and HL300 index 3701.
        histories = [
            (
                "b2b5 h7h6 g0e2 b7b8 b0c2 e6e5 a3a4 c9e7 c3c4 b9d8 "
                "h0f1 h9g7 c2d4 g6g5 c4c5 e5e4 d4c6 d8c6 c5c6 e4e3 "
                "b5e5 b8e8 e5e8 d9e8 f1e3 a9d9 c6d6 d9d6 a0b0 h6e6 "
                "b0b9 e8d9 f0e1 d6d3 h2h3 i9h9 e3f5 h9h3 f5g7 e6e3 "
                "i0f0 f9e8 b9b6 d3d1 g7f5 e3e4 f5d6 e4e3 b6a6 d1d3 "
                "a6c6 h3g3 i3i4 g3g4 d6f5 e3e5 c6e6 g4e4 f0f2 g5g4"
            ).split(),
            (
                "g0e2 g9e7 e3e4 h9g7 h2h5 h7i7 i0i1 b7a7 b2b3 a9a8 "
                "a0a1 b9c7 a3a4 a8h8 i1h1 h8b8 a1b1 g6g5 h5h6 a7a4 "
                "h6c6 b8b6 h1h7 b6c6 h7g7 c6c3 b3b8 i7i3 b1b4 i9i8 "
                "b0a2 c3a3 b4b7 c7d5 a2b0 a3g3 b8b9 i8i7 g7g8 d5f4"
            ).split(),
        ]
        profiles = [parent(), relabel_variants()[1][225][1]]
        self.assertEqual(
            _validate_block((profiles, histories)),
            [
                (["e2g4", "f5h6"], {"e2g4": -23, "f5h6": 794}),
                (["b7d7", "g8d8"], {"b7d7": 805, "g8d8": -134}),
            ],
        )
        g = xq.Game()
        for move in histories[0]:
            g.push(move)
        # Loading only the final board hides the first disagreement.
        fen_only = xq.Game(g.fen())
        for v in profiles:
            report = engine(v).run(fen_only, nodes=4000, depth=64)
            self.assertEqual(report["lines"][0][1][0], "f5h6")
