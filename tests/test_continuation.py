"""The optional v17 suffix changes continuation history only."""

import tempfile
import unittest
from pathlib import Path

import xq_native as xq

from arena.uci import UCI
from hl.layout import METHODS, V4
from learn.model import engine, identity
from tools.confirm600 import model_bytes
from tune import retest, screen
from tune.challenge import VERSIONS
from tune.recipes import CONTINUATION, PARENT, S259, V16, V17, read

BASE = read("models/dev595/s259.txt", S259, V16)
HISTORY = (
    "c3c4 h7c7 g0e2 i6i5 c0a2 c9e7 b0c2 b7b5 d0e1 b5a5 c2d4 "
    "h9g7 d4c6 i9h9 b2c2 a9a8 a0b0 a5a2 b0b9 a2e2 e1d0"
)


class Continuation(unittest.TestCase):
    def setUp(self):
        self.game = xq.Game()
        for move in HISTORY.split():
            self.game.push(move)

    def report(self, search, **options):
        return search.run(self.game, nodes=4000, depth=64, **options)

    def test_rate_eight_screen(self):
        spec = screen.SERIES["continuation"]
        base, candidates = spec.models()
        self.assertEqual(identity(base), PARENT)
        self.assertEqual(retest.slate("continuation"), (CONTINUATION, (0,)))
        self.assertEqual(candidates, {269: ("S259 continuation_rate=8", BASE + [8])})
        self.assertEqual(screen.primary(269, base), BASE)
        self.assertEqual(screen.parent_sha(269), S259)
        self.assertNotEqual(spec.sha, screen.pool_sha(268))
        with self.assertRaisesRegex(ValueError, "mixed opening pools"):
            screen.run(None, None, [268, 269], False)

    def test_rate_and_reset(self):
        # Cold 4k reports from S259 and the isolated rate-8 experiment.
        old = self.report(engine(BASE))
        trial = engine(BASE + [8])
        new = self.report(trial)
        for r, move, score, qnodes, hints in (
            (old, "h9h8", -82, 3515, 348),
            (new, "h9h4", -81, 3466, 394),
        ):
            self.assertEqual((r["depth"], r["nodes"]), (4, 4000))
            self.assertEqual((r["qnodes"], r["hints"]), (qnodes, hints))
            value, pv, exact = r["lines"][0]
            self.assertEqual((value, pv[0], exact), (score, move, True))
        trial.clear()
        self.assertEqual(self.report(trial), new)
        for v in (BASE, BASE + [0], []):
            trial.configure(BASE + [8])
            self.assertEqual(self.report(trial), new)
            trial.configure(v)
            self.assertEqual(self.report(trial), old if v else self.report(engine([])))

    def test_bounds_and_gates(self):
        trial = engine(BASE + [64])
        for rate in (-1, 65):
            with self.assertRaisesRegex(ValueError, "continuation rate"):
                trial.configure(BASE + [rate])
        with self.assertRaisesRegex(ValueError, "tempo"):
            trial.configure(BASE[:-1] + [65, 8])
        self.assertEqual(
            xq.model_score(self.game, BASE + [64]), xq.model_score(self.game, BASE)
        )
        disabled = BASE.copy()
        disabled[V4 + METHODS.index("continuation")] = 0
        for v, options in (
            (disabled, {}),
            (BASE, dict(prune=False)),
            (BASE, dict(ordering=False)),
        ):
            expected = self.report(engine(v), **options)
            self.assertEqual(self.report(engine(v + [8]), **options), expected)

    def test_uci_and_hash_resize(self):
        exe = Path(xq.__file__).with_name("b0")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.txt"
            for v, move in ((BASE, "h9h8"), (BASE + [0], "h9h8"), (BASE + [8], "h9h4")):
                path.write_bytes(model_bytes(v))
                with UCI([exe, "--model", path]) as u:
                    self.assertEqual(u.name, VERSIONS[len(v)])
                    if len(v) == V17:
                        self.assertEqual(u.name, "XiangqiHL HL v0.0.17")
                    u.configure(Hash=2)
                    u.configure(Hash=1)
                    u.new_game()
                    u._send("position startpos moves " + HISTORY)
                    u._send("go nodes 4000")
                    lines = u._until(lambda s: s.startswith("bestmove"))
                    self.assertEqual(lines[-1], "bestmove " + move)
