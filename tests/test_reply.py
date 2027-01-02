"""The time-management trial changes one UCI option on one shared model."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench.archive import digest, encoded
from tune import openings, reply, timed


class FastReply(unittest.TestCase):
    def test_paired_options(self):
        self.assertEqual(reply.ROLES, ["FastReply", "S70"])
        self.assertEqual(reply.NAMES, dict.fromkeys(reply.ROLES, "XiangqiHL HL v0.0.7"))
        self.check_options(reply.ROLES, reply.OPTIONS)
        self.check_options(reply.ADAPTIVE_ROLES, reply.ADAPTIVE_OPTIONS)

    def check_options(self, players, options):
        op = dict(seed=1, family_id="a", moves=[])
        option = players[0]
        games = []
        for roles in (players, players[::-1]):
            games.append(
                dict(
                    engine_ids=roles,
                    uci=[
                        [f"> setoption name {option} value {str(r == option).lower()}"]
                        for r in roles
                    ],
                )
            )
        with tempfile.TemporaryDirectory() as folder, patch.object(timed, "verify"):
            task = op, "pair", Path(folder), {}
            path = Path(folder) / "pair.gz"
            path.write_bytes(gzip.compress(encoded(games)))
            timed.work(task, roles=players, options=options)
            for log in ([], games[0]["uci"][0], games[1]["uci"][0] * 2):
                games[1]["uci"][0] = log
                path.write_bytes(gzip.compress(encoded(games)))
                with self.assertRaisesRegex(ValueError, "unexpected UCI setting"):
                    timed.work(task, roles=players, options=options)

    def test_same_binary_and_stage_gates(self):
        self.check_gates(False, "REPLY_SHA", reply.ROLES, reply.OPTIONS)
        self.check_gates(
            True, "ADAPTIVE_SHA", reply.ADAPTIVE_ROLES, reply.ADAPTIVE_OPTIONS
        )

    def check_gates(self, adaptive, pool_sha, roles, options):
        for smoke, pre, count in (
            (0.54, 0.6, 1),
            (0.546875, 0.5, 2),
            (0.546875, 0.51, 3),
        ):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                pool = root / "pools.json"
                pool.write_bytes(encoded({}))
                binary = root / "b0"
                binary.write_bytes(b"fixed")
                with self.assertRaisesRegex(ValueError, "unexpected opening pool"):
                    reply.run(root, binary, 1, "confirm", adaptive=adaptive)

                def run_stage(pools, dest, commands, paths, hashes, n, stages, **kw):
                    self.assertEqual(commands[roles[0]], commands[roles[1]])
                    self.assertEqual(paths[0], binary)
                    self.assertEqual(hashes, [digest(p) for p in paths])
                    self.assertEqual(kw["roles"], roles)
                    self.assertEqual(kw["options"], options)
                    (stage,) = stages
                    score = {"smoke": smoke, "pre": pre, "confirm": 0.5}[stage]
                    (dest / f"{stage}.json").write_bytes(encoded(dict(score=score)))

                with patch.object(reply, pool_sha, digest(pool)), patch.object(
                    timed, "run_stages", side_effect=run_stage
                ) as play:
                    reply.run(root, binary, 1, "confirm", adaptive=adaptive)
                    self.assertEqual(play.call_count, count)

    def test_adaptive_binding_and_resume(self):
        start, sizes, _, sha = openings.POOLS["adaptive"]
        self.assertEqual((start, sha), (287532001, reply.ADAPTIVE_SHA))
        self.assertEqual(sizes, dict(smoke=64, pre=256, confirm=256))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pool, binary = root / "pools.json", root / "b0"
            pool.write_bytes(encoded({}))
            binary.write_bytes(b"fixed")
            model = Path("models/dev595/s156.txt").resolve()
            roles = ["AdaptiveTime", "S156"]
            options = {
                "AdaptiveTime": {"AdaptiveTime": True},
                "S156": {"AdaptiveTime": False},
            }
            with patch.object(reply, "ADAPTIVE_SHA", digest(pool)), patch.object(
                timed, "run_stages", side_effect=RuntimeError("interrupted")
            ) as play:
                with self.assertRaisesRegex(ValueError, "one shared binary"):
                    reply.run(root, binary, 1, "smoke", baseline=binary, adaptive=True)
                with self.assertRaisesRegex(ValueError, "unexpected opening pool"):
                    reply.run(root, binary, 1, "smoke")
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    reply.run(root, binary, 1, "smoke", adaptive=True)
                _, dest, commands, paths, hashes, _, stages = play.call_args.args
                self.assertEqual((dest, stages), (root / "adaptive", ["smoke"]))
                command = [str(binary), "--model", str(model)]
                self.assertEqual(commands, dict.fromkeys(roles, command))
                self.assertEqual(paths, [binary, model, pool, Path(reply.xq.__file__)])
                self.assertEqual(play.call_args.kwargs["sizes"], sizes)
                manifest = json.loads((dest / "manifest.json").read_bytes())
                self.assertEqual(manifest["model"], reply.S156)
                self.assertEqual(manifest["files"], hashes)
                self.assertEqual(manifest["pools"], digest(pool))
                self.assertEqual(manifest["roles"], roles)
                self.assertEqual(
                    manifest["names"], dict.fromkeys(roles, "XiangqiHL HL v0.0.11")
                )
                self.assertEqual(manifest["options"], options)
                binary.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "conflicting archive"):
                    reply.run(root, binary, 1, "smoke", adaptive=True)
                play.assert_called_once()

    def test_s259_builds_bind_both_binaries_to_one_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pool = root / "pools.json"
            pool.write_bytes(encoded({}))
            new, old = root / "candidate", root / "baseline"
            new.write_bytes(b"new")
            old.write_bytes(b"original")
            with self.assertRaisesRegex(ValueError, "unexpected opening pool"):
                reply.run(root, new, 1, "smoke", s259_baseline=old)
            with self.assertRaisesRegex(ValueError, "one build comparison"):
                reply.run(root, new, 1, "smoke", baseline=old, s259_baseline=old)
            with self.assertRaisesRegex(ValueError, "one shared binary"):
                reply.run(root, new, 1, "smoke", adaptive=True, s259_baseline=old)
            with patch.object(reply, "BUILD259_SHA", digest(pool)):
                with self.assertRaisesRegex(ValueError, "different binaries"):
                    reply.run(root, new, 1, "smoke", s259_baseline=new)
                dest = root / "build259"
                model = Path("models/dev595/s259.txt").resolve()
                roles = ["BuildS259", "S259"]

                def play(pools, path, commands, paths, hashes, n, stages, **kw):
                    self.assertEqual(path, dest)
                    self.assertEqual(paths, [new, old, model, pool, Path(reply.xq.__file__)])
                    self.assertEqual(hashes, [digest(p) for p in paths])
                    self.assertEqual(kw["roles"], roles)
                    self.assertEqual(kw["names"], dict.fromkeys(roles, "XiangqiHL HL v0.0.16"))
                    self.assertEqual(kw["sizes"], openings.BUILD259_SIZES)
                    self.assertIsNone(kw["options"])
                    for role, binary in zip(roles, (new, old)):
                        self.assertEqual(commands[role], [str(binary), "--model", str(model)])
                    self.assertEqual(stages, ["smoke"])
                    (path / "smoke.json").write_bytes(encoded(dict(score=0.5)))

                with patch.object(timed, "run_stages", side_effect=play) as stages:
                    reply.run(root, new, 1, "confirm", s259_baseline=old)
                    manifest = json.loads((dest / "manifest.json").read_bytes())
                    self.assertEqual(manifest["model"], reply.S259)
                    self.assertEqual(manifest["pools"], digest(pool))
                    (dest / "smoke.json").unlink()  # Resume from the manifest alone.
                    old.write_bytes(b"other baseline")
                    with self.assertRaisesRegex(ValueError, "conflicting archive"):
                        reply.run(root, new, 1, "smoke", s259_baseline=old)
                    stages.assert_called_once()

    def test_builds_require_distinct_binaries_and_their_own_pool(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pool = root / "pools.json"
            pool.write_bytes(encoded({}))
            new, old = root / "native", root / "release"
            new.write_bytes(b"same search")
            old.write_bytes(new.read_bytes())
            with patch.object(reply, "BUILD_SHA", digest(pool)):
                with self.assertRaisesRegex(ValueError, "different binaries"):
                    reply.run(root, new, 1, "smoke", baseline=old)
                with self.assertRaisesRegex(ValueError, "unexpected opening pool"):
                    reply.run(root, new, 1, "smoke")
                old.write_bytes(b"baseline")

                def stage(pools, dest, commands, paths, hashes, n, stages, **kw):
                    self.assertEqual(paths[:2], [new, old])
                    self.assertEqual(hashes, [digest(path) for path in paths])
                    self.assertIsNone(kw["options"])
                    a, b = (commands[role] for role in kw["roles"])
                    self.assertEqual((a[0], b[0]), (str(new), str(old)))
                    self.assertEqual(a[1:], b[1:])
                    self.assertEqual(stages, ["smoke"])
                    (dest / "smoke.json").write_bytes(encoded(dict(score=0.5)))

                with patch.object(timed, "run_stages", side_effect=stage) as play:
                    reply.run(root, new, 1, "confirm", baseline=old)
                    play.assert_called_once()
