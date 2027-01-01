"""The time-management trial changes one UCI option on one shared model."""

import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench.archive import digest, encoded
from tune import reply, timed


class FastReply(unittest.TestCase):
    def test_paired_options(self):
        op = dict(seed=1, family_id="a", moves=[])
        games = []
        for roles in (reply.ROLES, reply.ROLES[::-1]):
            games.append(
                dict(
                    engine_ids=roles,
                    uci=[
                        [f"> setoption name FastReply value {str(r == 'FastReply').lower()}"]
                        for r in roles
                    ],
                )
            )
        with tempfile.TemporaryDirectory() as folder, patch.object(timed, "verify"):
            task = op, "pair", Path(folder), {}
            path = Path(folder) / "pair.gz"
            path.write_bytes(gzip.compress(encoded(games)))
            timed.work(task, roles=reply.ROLES, options=reply.OPTIONS)
            for log in ([], games[0]["uci"][0], games[1]["uci"][0] * 2):
                games[1]["uci"][0] = log
                path.write_bytes(gzip.compress(encoded(games)))
                with self.assertRaisesRegex(ValueError, "unexpected UCI setting"):
                    timed.work(task, roles=reply.ROLES, options=reply.OPTIONS)

    def test_same_binary_and_stage_gates(self):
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
                    reply.run(root, binary, 1, "confirm")

                def run_stage(pools, dest, commands, paths, hashes, n, stages, **kw):
                    self.assertEqual(commands["FastReply"], commands["S70"])
                    self.assertEqual(paths[0], binary)
                    self.assertEqual(hashes, [digest(p) for p in paths])
                    self.assertEqual(kw["options"], reply.OPTIONS)
                    (stage,) = stages
                    score = {"smoke": smoke, "pre": pre, "confirm": 0.5}[stage]
                    (dest / f"{stage}.json").write_bytes(encoded(dict(score=score)))

                with patch.object(reply, "REPLY_SHA", digest(pool)), patch.object(
                    timed, "run_stages", side_effect=run_stage
                ) as play:
                    reply.run(root, binary, 1, "confirm")
                    self.assertEqual(play.call_count, count)
