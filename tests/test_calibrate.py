"""External node commands and paired differences on the same opening families."""

import gzip
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from arena.referee import START, Referee
from bench.archive import digest, encoded
from tune import calibrate, timed


class Calibration(unittest.TestCase):
    def test_family_order_and_small_results(self):
        def stub(task, *, roles, mode, names):
            op, key, _, _ = task
            self.assertEqual(roles, [key.split("-")[0], "pika"])
            self.assertEqual(mode, calibrate.BUDGET)
            if roles[0] == "S70":
                self.assertEqual(names["S70"], "XiangqiHL HL v0.0.7")
            return (
                dict(
                    family=op["family_id"],
                    games=[
                        dict(result=r, moves=[r], trace=["large"])
                        for r in ("1-0", "0-1")
                    ],
                ),
                "digest",
            )

        with patch.object(calibrate, "work", side_effect=stub):
            for i, order in enumerate((timed.ROLES, timed.ROLES[::-1])):
                result = calibrate.family((i, dict(family_id="one"), None, None, None))
                self.assertEqual(list(result), order)
                for pair, sha in result.values():
                    self.assertEqual((pair["family"], sha), ("one", "digest"))
                    self.assertNotIn("trace", pair["games"][0])
            row = calibrate.family(
                (0, dict(family_id="one"), None, None, None), roles=["S70"]
            )
            self.assertEqual(list(row), ["S70"])
        with self.assertRaisesRegex(ValueError, "distinct"):
            calibrate.run(None, None, None, [1, 1])

    def test_challenge_bindings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "separate"):
                calibrate.challenge_inputs(root, root, None)
            new = root / "new"
            (new / "challenge").mkdir(parents=True)
            binary = new / "b0"
            binary.write_bytes(b"timed build")
            models = [Path(f"models/dev595/{name}.txt") for name in ("s70", "s46")]
            files = [digest(p) for p in [binary, *models]]
            info = dict(
                slot=70,
                clock=[10000, 100],
                roles=["S70", "S46"],
                files=files,
                pools=calibrate.PROBE_SHA,
                model=calibrate.S70,
                parent=calibrate.S46,
            )
            (new / "challenge/manifest.json").write_bytes(encoded(info))
            old = root / "calibration"
            old.mkdir()
            (root / "timed").mkdir()
            ref_files = ["previous", calibrate.BUILD_SHA, files[2], "parent"]
            ref = dict(
                model=calibrate.S46,
                parent=calibrate.PARENT,
                pools=calibrate.SHA,
                files=ref_files,
            )
            (root / "timed/manifest.json").write_bytes(encoded(ref))
            for name in ("manifest.json", "report.json"):
                (old / name).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "changed reference"):
                calibrate.challenge_inputs(root, new, binary)
            manifest = dict(
                files=ref_files,
                roles=timed.ROLES,
                pools=calibrate.SHA,
                nodes=[32000, 300],
                pika=calibrate.HASHES,
                families=256,
            )
            (old / "manifest.json").write_bytes(encoded(manifest))
            trial = dict(files=["pair"] * 256)
            (old / "report.json").write_bytes(encoded(dict(Trial=trial)))
            paths, frozen, result = calibrate.challenge_inputs(root, new, binary)
            self.assertEqual(result, trial)
            self.assertEqual(frozen, [digest(p) for p in paths])
            binary.write_bytes(b"other build")
            with self.assertRaisesRegex(ValueError, "S70 challenge"):
                calibrate.challenge_inputs(root, new, binary)

    def test_node_commands(self):
        moves = ["b0c2", "b9c7", "c2b0", "c7b9"] * 2
        ref = Referee()
        for m in moves:
            ref.push(m)
        result, reason = ref.verdict()[:2]
        op = dict(family_id="one", seed=1, moves=moves[:1])
        roles = ["Trial", "pika"]
        games = []
        for color, players in (("w", roles), ("b", roles[::-1])):
            trace = []
            for i in range(1, len(moves)):
                if players[i % 2] == "pika":
                    trace.append(dict(go="go nodes 300", nodes=360, depth=3))
                else:
                    trace.append(dict(go="go nodes 32000", nodes=32000, depth=6))
            games.append(
                dict(
                    color=color,
                    pair_id="Trial-000",
                    engine_ids=players,
                    family_id="one",
                    seed=1,
                    start_fen=START,
                    moves=moves,
                    prefix=1,
                    clock=[0, 0],
                    trace=trace,
                    final=ref.state.fen(),
                    result=result,
                    reason=reason,
                    exit=[0, 0],
                )
            )

        def verify():
            return timed.verify(
                op, "Trial-000", games, roles=roles, mode=calibrate.BUDGET
            )

        self.assertEqual(verify()["games"], games)
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            calibrate, "work"
        ) as play:
            source = Path(tmp)
            path = source / "Trial-000.gz"
            path.write_bytes(gzip.compress(encoded(games)))
            task = (0, op, source, digest(path))
            self.assertEqual(calibrate.replay(task)[1], digest(path))
            with self.assertRaisesRegex(ValueError, "header"):
                calibrate.replay((0, {**op, "seed": 2}, source, digest(path)))
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed pair"):
                calibrate.replay(task)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                calibrate.replay(task)
            self.assertFalse(path.exists())
            play.assert_not_called()
        games[1]["trace"][0]["nodes"] = 31999
        with self.assertRaisesRegex(ValueError, "node count"):
            verify()
        games[1]["trace"][0]["depth"] = 64
        verify()
        games[0]["trace"][0]["go"] = "go nodes 32000"
        with self.assertRaisesRegex(ValueError, "node command"):
            verify()

    @unittest.skipUnless(find_spec("numpy"), "bootstrap requires NumPy")
    def test_difference_is_paired(self):
        ops = [dict(family_id=str(i), moves=["b0c2"]) for i in range(2)]

        def pair(family, credit):
            games = [
                dict(result=r, moves=[r])
                for r in ("1-0", "0-1")[:: 1 if credit else -1]
            ]
            return dict(family=family, games=games), "digest"

        records = {role: [pair("0", True), pair("1", False)] for role in timed.ROLES}
        report = calibrate.summarize(ops, records)
        self.assertEqual(report["difference"], dict(mean=0, low=0, high=0))
        records["S70"] = [pair("0", True), pair("1", True)]
        result = calibrate.summarize(ops, records, calibrate.CHALLENGE)
        self.assertEqual(list(result), ["S70", "Trial", "difference"])
        self.assertEqual(result["difference"]["mean"], 0.5)
        records["Trial"].reverse()
        with self.assertRaisesRegex(ValueError, "unpaired"):
            calibrate.summarize(ops, records)
