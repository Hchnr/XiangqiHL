import json
import tempfile
import unittest
from pathlib import Path

import xq_native as xq

from arena.referee import Referee
from arena.uci import UCI
from bench.confirm import roles
from bench.exchange200 import check
from bench.profiles200 import DEFAULT, restore
from hl.layout import EXTRA, V4, initial, variant_id
from learn.model import engine
from tests.vectors import A, B, C


class Season200(unittest.TestCase):
    def test_models(self):
        versions, champion = restore()
        self.assertEqual(champion, 196)
        self.assertEqual(len({variant_id(x) for x in versions.values()}), 101)
        for v in versions.values():
            e = engine(v)
            self.assertEqual(e.run(xq.Game(A), depth=1)["lines"][0][0], 29999)
            pv = e.run(xq.Game(B), depth=1, force="a4e4")["lines"][0][1]
            self.assertEqual(pv[:2], ["a4e4", "b6e6"])
        selected = list(map(int, (DEFAULT / "selected.txt").read_text().split()))
        self.assertEqual(versions[196], selected)
        self.assertEqual(
            variant_id(selected),
            "611773c2440d9b6dc6a7d31e091f4159385ff7b76434b9226bb38a117ccdfc6c",
        )
        control = initial()
        control[V4:EXTRA] = selected[V4:EXTRA]
        self.assertEqual(
            control, list(map(int, (DEFAULT / "control.txt").read_text().split()))
        )

    def test_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            lines = (DEFAULT / "profiles.jsonl").read_text().splitlines()
            raw = json.loads(lines[0])
            raw["set"][0][1] += 1
            (folder / "profiles.jsonl").write_text(
                json.dumps(raw) + "\n" + "\n".join(lines[1:])
            )
            with self.assertRaisesRegex(ValueError, "profile digest"):
                restore(folder)

    def test_matchups(self):
        self.assertEqual(roles("pre", False), ("HL", "B0"))
        self.assertEqual(roles("confirm", True), ("Trial", "R096"))
        self.assertEqual(roles("ablate", True), ("Trial", "Control"))
        self.assertEqual(roles("baseline", True), ("R096", "pika"))
        self.assertEqual(roles("ladder", True), ("Trial", "pika"))

    def test_target_oracle(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "games.json"
            p.write_text(json.dumps([dict(moves="b2e2 b9c7 b0c2 a9b9".split())]))
            self.assertEqual(check(p)["positions"], 4)

    def test_uci(self):
        for name in ("selected.txt", "control.txt"):
            p = DEFAULT / name
            extension = engine(list(map(int, p.read_text().split())))
            with UCI([Path(xq.__file__).with_name("b0"), "--model", p]) as u:
                self.assertEqual(u.name, "XiangqiHL HL v0.0.5")
                u.configure(Hash=1)
                for fen in [xq.START, A, B, C]:
                    ref = Referee(fen)
                    g = xq.Game(fen)
                    u.new_game()
                    extension.clear()
                    for _ in range(12):
                        if ref.verdict()[0] != "*":
                            break
                        m = u.bestmove(ref, 2000)
                        self.assertEqual(
                            m, extension.run(g, 2000, 64)["lines"][0][1][0]
                        )
                        g.push(m)
                        ref.push(m)
                    self.assertEqual(ref.verdict(), g.verdict())
