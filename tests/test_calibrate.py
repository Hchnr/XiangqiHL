"""External node commands and paired differences on the same opening families."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

from arena.referee import START, Referee
from tune import calibrate, timed


class Calibration(unittest.TestCase):
    def test_family_order_and_small_results(self):
        def stub(task, *, roles, mode):
            op, key, _, _ = task
            self.assertEqual(roles, [key.split("-")[0], "pika"])
            self.assertEqual(mode, calibrate.BUDGET)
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
        with self.assertRaisesRegex(ValueError, "distinct"):
            calibrate.run(None, None, None, [1, 1])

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
                    pair_id="p",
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
            return timed.verify(op, "p", games, roles=roles, mode=calibrate.BUDGET)

        self.assertEqual(verify()["games"], games)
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
        records["Trial"].reverse()
        with self.assertRaisesRegex(ValueError, "unpaired"):
            calibrate.summarize(ops, records)
