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
