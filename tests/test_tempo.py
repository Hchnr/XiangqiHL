"""Search tempo and its v18 discount stay outside the placement cache."""

import tempfile
import unittest
from pathlib import Path

import xq_native as xq

from arena.uci import UCI
from hl.layout import SIZE, V4, W
from learn.model import O, engine
from tests.vectors import A
from tune.recipes import S225, S259, V16, V18, read

PARENT = read("models/dev595/s225.txt", S225, SIZE + 8 + 588 + 225 + 1)
V15 = PARENT + [0] * (75 + 175 + 2 + 16)
FLAT = [0] * len(V15)
FLAT[O["late"]] = 1


class Tempo(unittest.TestCase):
    def test_turn_reversal_on_warm_cache(self):
        # Both moves lead to the same four pieces on the same squares.
        # Reuse a single search in both orders without clearing its cache.
        roots = [
            ("5k3/9/9/6n2/9/9/9/9/9/R2K5 w", "a0a1"),
            ("5k3/7n1/9/9/9/9/9/9/R8/3K5 b", "h8g6"),
        ]
        cases = (([-64], -64), ([10], 10), ([64], 64), ([24, 8, 2, 9], 15))
        for suffix, bonus in cases:
            model = V15 + suffix
            for order in (roots, roots[::-1]):
                search = engine(model)
                raw = []
                for fen, move in order:
                    g = xq.Game(fen)
                    r = search.run(g, depth=1, qsearch=False, force=move)
                    g.push(move)
                    score = xq.model_score(g, PARENT)
                    self.assertEqual(xq.model_score(g, model), score)
                    self.assertEqual(r["lines"], [(-score - bonus, [move], True)])
                    raw.append((g.fen().split()[0], score))
                self.assertEqual(raw[0], (raw[1][0], -raw[1][1]))

    def test_discount_after_a_capture(self):
        # At the start both players have 22 attackers in total. Taking the
        # horse on b9 crosses the threshold for the first time.
        game = xq.Game()
        search = engine(FLAT + [24, 0, 21, 9])
        for move, bonus in (("a3a4", 24), ("b2b9", 15), ("b2b9", 15), ("a3a4", 24)):
            r = search.run(game, depth=1, force=move, qsearch=False)
            self.assertEqual(r["lines"], [(-bonus, [move], True)])
        # Far below the threshold, still apply the discount only once.
        sparse = xq.Game("3ak4/9/9/9/6R2/4P4/9/9/9/4K4 w")
        self.assertEqual(sparse.captures()[4], 2)  # rook and pawn, no advisor
        self.assertEqual(search.run(sparse, depth=1, force="g5g6")["lines"][0][0], -15)
        mate = search.run(xq.Game(A), depth=1, force="a4e4")
        self.assertEqual(mate["lines"][0][0], 29999)

    def test_discount_bounds_padding_and_reset(self):
        base = read("models/dev595/s259.txt", S259, V16)
        trial = engine(base + [8, 1, 24])
        for pair in ([-1, 1], [23, 1], [0, 1], [1, 0], [1, -1], [1, 25]):
            with self.assertRaisesRegex(ValueError, "tempo discount"):
                trial.configure(base + [8] + pair)
        for suffix in ([8, 1], [8, 1, 24, 0], [65, 1, 24]):
            with self.assertRaises(ValueError):
                trial.configure(base + suffix)
        game = xq.Game()
        no_tempo = engine(base[:-1] + [0, 8]).run(game, nodes=4000)
        for v in (base, base + [8], V15 + [-64, 0]):
            expected = engine(v).run(game, nodes=4000)
            trial.configure(base + [8, 22, 24])
            self.assertEqual(trial.run(game, nodes=4000), no_tempo)
            trial.configure(v)
            self.assertEqual(trial.run(game, nodes=4000), expected)
            padded = v + [0] * (V18 - len(v))
            self.assertEqual(engine(padded).run(game, nodes=4000), expected)

    def test_leaf_parity_and_terminal_priority(self):
        for bonus in (-23, 11):
            e = engine(FLAT + [bonus])
            for depth in (1, 2):
                r = e.run(xq.Game(), depth=depth, qsearch=False, prune=False)
                self.assertEqual(r["lines"][0][0], (-1) ** depth * bonus)
            # QDepth zero uses stand pat at the first quiet leaf.
            r = e.run(xq.Game(), depth=1, force="a3a4")
            self.assertEqual(r["lines"], [(-bonus, ["a3a4"], True)])
            r = e.run(xq.Game(A), depth=1, force="a4e4")
            self.assertEqual(r["lines"][0][0], 29999)

    def test_after_scale_and_clipping(self):
        # Exercise nonzero v12–15 settings with a rook on the exposed wing.
        prefix = PARENT + [128] * 75 + [i % 7 for i in range(175)] + [2, 1]
        model = prefix + [37] + [0] * 15
        g = xq.Game("3ak4/9/9/9/6R2/4P4/9/9/9/4K4 w")
        r = engine(model + [13]).run(g, depth=1, qsearch=False, force="g5g6")
        g.push("g5g6")
        raw = xq.model_score(g, model)
        self.assertNotEqual(raw, xq.model_score(g, prefix))
        self.assertEqual(r["lines"][0][0], -raw - 13)

        big = FLAT.copy()
        big[W + 350 : W + 356] = [2000] * 6
        for turn, move, sign in (("w", "a3a4", 1), ("b", "f9f8", -1)):
            g = xq.Game("5k3/9/9/9/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR " + turn)
            for bonus in (-64, 64):
                e = engine(big + [bonus])
                r = e.run(g, depth=1, qsearch=False, force=move)
                expected = max(-27000, min(27000, sign * 27000 - bonus))
                self.assertEqual(r["lines"][0][0], expected)

    def test_bounds_padding_and_reset(self):
        trial = engine(V15 + [17])
        for value in (-65, 65):
            with self.assertRaisesRegex(ValueError, "tempo"):
                trial.configure(V15 + [value])
        with self.assertRaises(ValueError):
            trial.configure(V15 + [1, 0, 0])
        # Every legacy suffix, plus the no-model baseline, clears tempo.
        g = xq.Game()
        sizes = [V4, SIZE, SIZE + 4, SIZE + 6, SIZE + 8, len(PARENT) - 226]
        sizes += [len(PARENT) + n for n in (-1, 0, 75, 250, 252, 268)]
        for size in [0, *sizes]:
            v = V15[:size]
            trial.configure(V15 + [17])
            trial.run(g, depth=1)
            trial.configure(v)
            expected = engine(v).run(g, nodes=2048)
            self.assertEqual(trial.run(g, nodes=2048), expected)
            if v:
                padded = v + [0] * (len(V15) + 1 - size)
                self.assertEqual(engine(padded).run(g, nodes=2048), expected)

    def test_uci_version_and_hash_resize(self):
        from tune.challenge import VERSIONS

        exe = Path(xq.__file__).with_name("b0")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.txt"
            for v, version, score in (
                (FLAT, 15, 0),
                (FLAT + [12], 16, -12),
                (FLAT + [24, 8, 22, 9], 18, -15),
            ):
                path.write_text(" ".join(map(str, v)) + "\n")
                with UCI([exe, "--model", path]) as u:
                    self.assertEqual(u.name, f"XiangqiHL HL v0.0.{version}")
                    self.assertEqual(u.name, VERSIONS[len(v)])
                    u.configure(Hash=2, QSearch=False)
                    u.new_game()
                    u._send("position startpos")
                    u._send("go depth 1")
                    lines = u._until(lambda s: s.startswith("bestmove"))
                    self.assertIn(f" score cp {score} nodes ", "\n".join(lines))
