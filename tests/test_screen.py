import csv
from pathlib import Path
import unittest

from learn.model import engine, identity
from tune.openings import PROBE_SHA, PROBE_SIZES, SHA
from tune.recipes import (
    BONUS,
    FOLLOWUPS,
    NEXT,
    PARENT,
    PROBES,
    S46,
    S156_SLOTS,
    S225_SLOTS,
    S259_SLOTS,
    probe_variants,
    variants,
)
from tune.screen import SERIES, jobs, pool_sha, replay_pair, summarize, verify_record
from tune.retest import BLOCKS, COUNT, PROBE_BLOCKS, REFINEMENTS, RESERVED, allocate


def pools():
    return {
        role: [{"family_id": f"{role}{i}"} for i in range(2 * width)]
        for role, width in (("screen", 64), ("anchor", 16))
    }


class FixedOpponent(unittest.TestCase):
    def test_probe_series(self):
        base, original = variants()
        opponent = original[46][1]
        anchor, trials = probe_variants()
        self.assertEqual(anchor, base)
        self.assertEqual(list(trials), list(PROBES))
        self.assertNotEqual(SHA, PROBE_SHA)
        self.assertEqual(pool_sha(PROBES.start - 1), SHA)
        p = {
            role: [dict(family_id=f"{role}{i}") for i in range(n)]
            for role, n in PROBE_SIZES.items()
        }
        seen = set()
        models = {identity(v) for _, v in original}
        for i, (_, v) in trials.items():
            engine(v)
            self.assertNotIn(identity(v), models)
            models.add(identity(v))
            self.assertEqual(pool_sha(i), PROBE_SHA)
            tasks = jobs(p, i, v, base)
            self.assertTrue(all(t[2] == opponent for t in tasks[:64]))
            self.assertTrue(all(t[2] == base for t in tasks[64:]))
            families = {t[0]["family_id"] for t in tasks}
            self.assertTrue(seen.isdisjoint(families))
            seen.update(families)
        self.assertEqual(len(seen), PROBE_SIZES["screen"] + PROBE_SIZES["anchor"])

    def test_probe_retest_allocation(self):
        results = {
            i: dict(passed=True, screen=dict(score=0.6), anchor=dict(score=0.5))
            for i in PROBES
        }
        with self.assertRaisesRegex(ValueError, "incomplete"):
            allocate(results)
        blocks = allocate(results, group="probes")
        self.assertEqual(blocks, dict(zip(PROBES, PROBE_BLOCKS)))
        families = [i for b in blocks.values() for i in range(64 * b, 64 * b + COUNT)]
        self.assertEqual(families, list(range(PROBE_SIZES["retest"])))
        del results[PROBES[-1]]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            allocate(results, group="probes")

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

    def test_frozen_development_model(self):
        _, trials = variants()
        saved = list(map(int, Path("models/dev595/s46.txt").read_text().split()))
        self.assertEqual(saved, trials[46][1])
        self.assertEqual(saved, trials[13][1] + [5, 3, 10, 1])
        self.assertEqual(
            identity(saved),
            "2f6007f3db03bfdd4bde0cb9a98d429ca29d9c2eb0803ffcd902d5c4f686fa80",
        )

    def test_frozen_probe_winner(self):
        parent = list(map(int, Path("models/dev595/s46.txt").read_text().split()))
        saved = list(map(int, Path("models/dev595/s70.txt").read_text().split()))
        self.assertEqual(saved, probe_variants()[1][70][1])
        self.assertEqual(saved, parent + [3, 0])
        self.assertEqual(
            identity(saved),
            "1ec746a121d7c704d21fbaecfe4fe57506a2d24ec4f1199e7a70c4177abf17ae",
        )

    def test_material_only(self):
        base, trials = variants()
        for i, width in ((49, 6), (50, 27)):
            full, half = trials[i][1], trials[i + 2][1]
            for v in (full, half):
                self.assertEqual(v[:364], base[:364])
                self.assertEqual(v[364 + width :], base[364 + width :])
            self.assertEqual(
                [x - b for x, b in zip(half, base)],
                [round((x - b) / 2) for x, b in zip(full, base)],
            )

    def test_s46_challengers(self):
        base, trials = variants()
        p = {
            role: [{"family_id": f"{role}{i}"} for i in range(len(trials) * width)]
            for role, width in (("screen", 64), ("anchor", 16))
        }
        for i in (NEXT - 1, *range(NEXT, len(trials))):
            tasks = jobs(p, i, trials[i][1], base)
            self.assertTrue(all(task[2] == base for task in tasks[64:]))
            main = base if i < NEXT else trials[46][1]
            self.assertTrue(all(task[2] == main for task in tasks[:64]))
            self.assertEqual(identity(main), PARENT if i < NEXT else S46)
        self.assertEqual(trials[53][1][:-2], trials[46][1][:-2])
        self.assertEqual(trials[53][1][-2:], [16, 1])

    def test_replay_rejects_invalid_records(self):
        from arena.referee import Referee

        ref = Referee()
        # Threefold repetition with no captures or checks.
        moves = ["b0c2", "b9c7", "c2b0", "c7b9"] * 2
        for move in moves:
            ref.push(move)
        result, reason = ref.verdict()[:2]
        self.assertEqual(result, "1/2-1/2")
        g = dict(
            moves=moves[3:],
            trace=[[2000, 1800, 3, 0]] * 5,
            final=ref.state.fen(),
            result=result,
            reason=reason,
        )
        task = (dict(moves=moves[:3]), [], [], "screen")
        pair = dict(games=[g, g])
        self.assertEqual(replay_pair((task, pair)), 10)
        for key, val in (
            ("reason", "insufficient"),
            ("result", "1-0"),
            ("trace", []),
            ("trace", [[1999, 1800, 3, 0]] * 5),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay_pair((task, dict(games=[g, {**g, key: val}])))

    def test_isolated_ordering_changes(self):
        from hl.layout import METHODS, PRIOR, V4
        from learn.model import O

        _, trials = variants()
        parent = trials[46][1]
        dest = trials[65][1]
        self.assertEqual(dest[:PRIOR], parent[:PRIOR])
        self.assertEqual(dest[PRIOR:V4], [round(0.75 * x) for x in parent[PRIOR:V4]])
        self.assertEqual(dest[V4:], parent[V4:])
        for i, offset, value in (
            (66, V4 + METHODS.index("penalty"), 0),
            (67, O["counter"], 600),
        ):
            trial = parent.copy()
            trial[offset] = value
            self.assertEqual(trials[i][1], trial)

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

    def test_s46_binding_and_budget(self):
        base, recipes = variants()
        parent = recipes[46][1]
        v = recipes[NEXT][1]
        tasks = [
            (
                dict(family_id=str(i)),
                v,
                parent if i < 64 else base,
                "screen" if i < 64 else "anchor",
            )
            for i in range(80)
        ]
        pairs = [
            dict(
                family=op["family_id"],
                role=role,
                games=[
                    dict(result="1-0", moves=["a3a4"], trace=[[2000, 1400, 3, 8]]),
                    dict(result="0-1", moves=["i3i4"], trace=[[2000, 1100, 4, -8]]),
                ],
            )
            for op, _, _, role in tasks
        ]
        data = dict(
            i=NEXT,
            model=identity(v),
            parent=S46,
            anchor_model=PARENT,
            native="1" * 64,
            pools=SHA,
            nodes=2000,
            pairs=pairs,
            **summarize(tasks, pairs),
        )
        self.assertTrue(verify_record(data, NEXT, tasks)["passed"])
        for key in ("native", "nodes", "pools", "passed", "parent", "anchor_model"):
            bad = data.copy()
            del bad[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_record(bad, NEXT, tasks)
        # These corruptions do not affect any published win/draw/loss count.
        g = pairs[-1]["games"][1]
        g["trace"][0][0] -= 1
        with self.assertRaisesRegex(ValueError, "node budget"):
            verify_record(data, NEXT, tasks)
        g["result"] = "*"
        with self.assertRaisesRegex(ValueError, "incomplete game"):
            verify_record(data, NEXT, tasks)

    def test_published_results(self):
        recipes = {}
        for spec in SERIES.values():
            _, group = spec.models()
            if isinstance(group, list):
                group = dict(enumerate(group))
            self.assertEqual(list(group), list(spec.slots))
            self.assertTrue(recipes.keys().isdisjoint(group))
            recipes.update(group)
        with Path("bench/dev595.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(recipes))
        self.assertEqual(sum(int(row["plies"]) for row in rows), 7262584)
        self.assertEqual(
            {row["id"] for row in rows[PROBES.start :] if int(row["passed"])},
            {
                "S69",
                "S70",
                "S71",
                "S92",
                "S99",
                "S122",
                "S123",
                "S133",
                "S134",
                "S136",
                "S142",
                "S156",
                "S157",
                "S163",
                "S165",
                "S168",
                "S174",
                "S182",
                "S195",
                "S216",
                "S217",
                "S219",
                "S220",
                "S222",
                "S225",
                "S231",
                "S233",
                "S235",
                "S236",
                "S240",
                "S242",
                "S243",
                "S244",
                "S246",
                "S247",
                "S253",
                "S254",
                "S256",
                "S257",
                "S258",
                "S259",
                "S260",
                "S266",
                "S268",
                "S307",
            },
        )
        for i, row in enumerate(rows):
            self.assertEqual(row["id"], f"S{i:02}")
            self.assertEqual(row["model_sha256"], identity(recipes[i][1]))
            self.assertEqual(row["setting"], recipes[i][0])
            opponent = (
                "S259"
                if i in S259_SLOTS
                else "S244"
                if i in BONUS
                else "S225"
                if i in S225_SLOTS
                else "S156"
                if i in S156_SLOTS
                else "S70"
                if i >= FOLLOWUPS.start
                else "S46" if i >= NEXT else "R595"
            )
            self.assertEqual(row["opponent"], opponent)
            for prefix, n in (("screen_", 128), ("anchor_", 32)):
                w, d, l = (int(row[prefix + col]) for col in ("w", "d", "l"))
                self.assertEqual(w + d + l, n)
                expected = (w + d / 2) / n
                self.assertEqual(float(row[prefix + "score"]), expected)
                self.assertEqual(
                    float(row[prefix + "red"]) + float(row[prefix + "black"]),
                    2 * expected,
                )
                self.assertIn(int(row[prefix + "different"]), range(n // 2 + 1))
            passes = (
                int(row["screen_different"]) > 0
                and float(row["screen_score"]) >= 0.546875
                and float(row["anchor_score"]) >= 0.4375
            )
            self.assertEqual(int(row["passed"]), int(passes))

    def test_rank_complete_slate_only(self):
        results = {i: dict(passed=False) for i in REFINEMENTS}
        self.assertEqual(allocate(results), {})
        for slot, screen, anchor in [
            (58, 0.59, 0.55),
            (62, 0.61, 0.5),
            (61, 0.61, 0.5),
            (60, 0.61, 0.58),
            (59, 0.58, 0.52),
        ]:
            results[slot] = dict(
                passed=True, screen=dict(score=screen), anchor=dict(score=anchor)
            )
        self.assertEqual(
            list(allocate(results).items()), [(60, 80), (61, 76), (62, 72), (58, 68)]
        )
        del results[53]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            allocate(results)

    def test_retest_blocks_are_reserved(self):
        _, recipes = variants()
        occupied = set(range(len(recipes) * 64))
        self.assertLess(max(BLOCKS), len(recipes))
        self.assertLess(max(REFINEMENTS), len(recipes))
        for block in (*BLOCKS.values(), *RESERVED):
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
