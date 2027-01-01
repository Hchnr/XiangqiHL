import unittest

from learn.model import engine, identity
from tune.recipes import PARENT, variants
from tune.screen import jobs, summarize, verify_record
from tune.retest import BLOCKS, COUNT


def pools():
    return {
        role: [{"family_id": f"{role}{i}"} for i in range(2 * width)]
        for role, width in (("screen", 64), ("anchor", 16))
    }


class FixedOpponent(unittest.TestCase):
    def test_models(self):
        base, trials = variants()
        self.assertEqual(identity(base), PARENT)
        self.assertEqual(
            len({identity(v) for _, v in trials} | {PARENT}), len(trials) + 1
        )
        for _, v in trials:
            engine(v)
        self.assertEqual(
            identity(trials[0][1]),
            "3bc9b53359ad3b31efb4774b3aeedb5314673ff0b8c2ac2b746bde0a6c9977a3",
        )
        self.assertEqual(
            identity(trials[29][1]),
            "43d5ff68e82e9b699e3b6fedfca0b00a7af3cb2972d3eb1880e3cdc6eb5eff82",
        )

    def test_slots(self):
        p = pools()
        a, b = [jobs(p, i, "trial", "base") for i in (0, 1)]
        self.assertEqual(b[0][0]["family_id"], "screen64")
        self.assertEqual(b[64][0]["family_id"], "anchor16")
        self.assertTrue(all(t[1:3] == ("trial", "base") for t in a + b))
        self.assertEqual(len({t[0]["family_id"] for t in a + b}), 160)
        for i in (-1, 2):
            with self.assertRaises(ValueError):
                jobs(p, i, [], [])
        p["anchor"][0] = p["screen"][0]
        with self.assertRaises(ValueError):
            jobs(p, 0, [], [])

    def test_retest_blocks_are_reserved(self):
        _, recipes = variants()
        occupied = set(range(len(recipes) * 64))
        for slot, block in BLOCKS.items():
            self.assertLess(slot, len(recipes))
            interval = range(block * 64, block * 64 + COUNT)
            self.assertLessEqual(interval.stop, 6400)
            self.assertTrue(occupied.isdisjoint(interval))
            occupied.update(interval)

    def test_score_and_pair_checks(self):
        tasks = jobs(pools(), 0, [], [])
        pairs = [
            dict(
                family=op["family_id"],
                role=role,
                games=[
                    dict(result="1-0", moves=["a3a4"]),
                    dict(result="0-1", moves=["i3i4"]),
                ],
            )
            for op, _, _, role in tasks
        ]
        self.assertTrue(summarize(tasks, pairs)["passed"])
        data = dict(i=0, model=identity([]), pairs=pairs, **summarize(tasks, pairs))
        self.assertTrue(verify_record(data, 0, tasks)["passed"])
        for k, value in (
            ("i", 2),
            ("model", "other"),
            ("passed", False),
            ("screen", {}),
            ("nodes", 3000),
            ("pools", "changed"),
        ):
            with self.subTest(field=k), self.assertRaises(ValueError):
                verify_record({**data, k: value}, 0, tasks)
        for p in pairs[64:]:
            p["games"][0]["result"] = "0-1"
            p["games"][1]["result"] = "1-0"
        self.assertFalse(summarize(tasks, pairs)["passed"])
        for bad in (pairs[:-1], list(reversed(pairs))):
            with self.assertRaises(ValueError):
                summarize(tasks, bad)
        pairs[0]["games"].pop()
        with self.assertRaises(ValueError):
            summarize(tasks, pairs)
