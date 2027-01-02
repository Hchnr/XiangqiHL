import unittest
from importlib.util import find_spec

import xq_native as xq
from learn.model import engine


@unittest.skipUnless(find_spec("numpy"), "requires NumPy")
class PairedLeaves(unittest.TestCase):
    def test_discount_uses_attacker_count_at_the_leaf(self):
        from tune.paired import leaf_terms
        from tune.relabel import reference_model

        game = xq.Game()
        state = game.state()
        v = reference_model("S259") + [0, 20, 12]
        search = engine(v)
        # The root has 22 attackers. Only the last qply crosses the
        # threshold in the even-length b2b6 line.
        cases = (("a0a1", 21, -24), ("b2b9", 20, -12), ("b2b6", 20, 12))
        for move, count, bonus in cases:
            search.clear()
            report = search.run(game, nodes=16000, depth=3, force=move)
            score, pv, exact = report["lines"][0]
            self.assertTrue(exact)
            for m in pv[:-1]:
                game.push(m)
            if move == "b2b6":
                self.assertEqual(game.captures()[4], 21)
            game.push(pv[-1])
            self.assertEqual(game.captures()[4], count)
            self.assertEqual(score, (-1) ** len(pv) * xq.model_score(game, v) + bonus)
            for _ in pv:
                game.pop()
            row = leaf_terms(search, v, game, move)
            self.assertIsNotNone(row)
            self.assertEqual((row[0], row[3]), (score, bonus))
            self.assertEqual(game.state(), state)

    def test_signed_tempo_is_outside_leaf_features(self):
        from hl.layout import EXTRA, PRIOR, SOURCE, W
        from tune.paired import leaf_terms
        from tune.recipes import V11
        from tune.relabel import reference_model

        base = reference_model("S259")
        search = engine(base)
        padded = base + [0]
        v17 = engine(padded)
        weights = base[W:PRIOR] + base[EXTRA:SOURCE]
        balance = base[V11 - 226 : V11 - 1]
        game = xq.Game()
        for side, odd, even in ((1, "a0a1", "b2b6"), (-1, "a6a5", "f9e8")):
            if side < 0:
                game.push("b0c2")
            state = game.state()
            for move, bonus in ((odd, -24), (even, 24)):
                row = leaf_terms(search, base, game, move)
                self.assertIsNotNone(row)
                score, features, (red, black), tempo = row
                self.assertEqual(tempo, bonus)
                again = leaf_terms(v17, padded, game, move)
                self.assertIsNotNone(again)
                self.assertEqual((again[0], again[3]), (score, bonus))
                static = int(features @ weights) + balance[red] - balance[black]
                self.assertEqual(score, side * static + bonus)
                self.assertEqual(game.state(), state)

    def test_restore_history_and_repeat_forced_scores(self):
        from tune.paired import parent, replay, stable_leaf

        base = parent()
        search = engine(base)
        game = xq.Game()
        history = []
        for played in ("b0c2", "b9c7"):
            before = game.state()
            moves = []
            expected = []
            for move in game.legal():
                row = stable_leaf(search, base, game, move)
                self.assertEqual(game.state(), before)
                if row is not None:
                    moves.append(move)
                    expected.append(row[0])
                    if len(moves) == 2:
                        break
            self.assertEqual(len(moves), 2)
            actual = replay(([base, base], [(history, *moves)]))
            self.assertEqual(actual, [expected + expected])
            game.push(played)
            history.append(played)
        self.assertEqual([game.pop(), game.pop()], history[::-1])
        self.assertEqual(game.fen(), xq.START)

    def test_new_horizon_rejects_unstable_stand_pat(self):
        from unittest.mock import Mock
        from tune.paired import parent, stable_leaf

        base = parent()
        game = xq.Game()
        game.push("b0c2")
        score = -xq.model_score(game, base)
        game.pop()
        search = Mock()
        search.run.side_effect = [
            dict(depth=3, lines=[(score, ["b0c2"], True)]),
            dict(depth=1, lines=[(score, ["b0c2", "b9c7"], True)]),
        ]
        self.assertIsNone(stable_leaf(search, base, game, "b0c2"))
        self.assertEqual(search.clear.call_count, 2)
        self.assertEqual(game.fen(), xq.START)

    def test_split_swap_and_frozen_material(self):
        import numpy as np
        from hl.layout import W
        from tune.paired import fit, parent

        base = parent()
        diff = np.zeros((32, 1017), dtype=np.int16)
        diff[:, 357] = 1
        diff[:, 350] = -1
        meta = np.zeros((32, 7), dtype=int)
        meta[:, 0] = np.arange(len(meta))
        meta[:, 2] = 180
        meta[:, 4] = 50
        expected = dict(fit(base, meta, diff))
        self.assertNotEqual(expected["pair_core"], base)
        for v in expected.values():
            self.assertEqual(v[W + 350 : W + 356], base[W + 350 : W + 356])
            self.assertEqual(v[-226:], base[-226:])
        held = meta[:, 0] % 8 == 0
        meta[held, 2:6] = (-600, 900, 50, -200)
        diff[held] *= -5
        self.assertEqual(dict(fit(base, meta, diff)), expected)
        meta[:, [2, 3, 4, 5]] = meta[:, [3, 2, 5, 4]]
        self.assertEqual(dict(fit(base, meta, -diff)), expected)

    def test_regret_and_clustered_differences(self):
        import numpy as np
        from tune.paired import measure

        games = np.array([0, 0, 8, 16])
        target = np.array([100, -100, 40, 0])
        scores = np.array([[0, 10], [40, -20], [30, 0], [50, -10]])
        r = measure(games, target, scores)
        self.assertEqual((r["held"], r["games"], r["hard"]), (4, 3, 2))
        self.assertEqual([c["mean"] for c in r["hard_credit"]], [0.25, 1.0])
        self.assertEqual([c["mean"] for c in r["regret"]], [37.5, 5.0])
        self.assertIsNone(r["hard_credit"][1]["se_diff"])
        empty = measure(games, target // 2, scores)
        self.assertIsNone(empty["hard_credit"][0]["mean"])
        self.assertAlmostEqual(
            r["regret"][1]["se_diff"], np.linalg.norm([-85, 52.5, 32.5]) / 4
        )
        self.assertEqual(measure(games, -target, -scores), r)
