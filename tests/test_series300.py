import json
import gzip
import tempfile
import unittest
from pathlib import Path
import sys
from copy import deepcopy

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from deep import series
    from deep.audit import shards
    from hl.layout import METHODS, V4, W
    from learn.model import identity
finally:
    sys.path.pop(0)


class StubPool:
    def __init__(self, fail_second=False):
        self.calls = 0
        self.fail_second = fail_second

    def map(self, func, jobs, chunksize=1):
        self.calls += 1
        if self.fail_second and self.calls == 2:
            raise RuntimeError('interrupted')
        return [dict(family=j[0]['family_id'], role=j[3], games=[]) for j in jobs]


class Series300(unittest.TestCase):
    def test_gate_and_interventions(self):
        self.assertTrue(series.accept({'score': .546875}, {'score': .4375}))
        self.assertFalse(series.accept({'score': .546874}, {'score': 1}))
        self.assertFalse(series.accept({'score': 1}, {'score': .4374}))
        parent = series.BASE.copy()
        result = series.apply(parent, ('search', [METHODS[0]]), {})
        self.assertNotEqual(identity(parent), identity(result))
        self.assertEqual(result[V4], 1 - parent[V4])
        self.assertEqual(parent, series.BASE)
        rows = {'fit': {'scope': [0], 'weights': [[W, 7]]}}
        parent[W] += 13
        result = series.apply(parent, ('fit', 'fit'), rows)
        self.assertEqual(result[W], series.BASE[W] + 7)

    def test_interrupted_shard_recovery_and_audit(self):
        pools = {name: [dict(family_id=f'{name}{i}', moves=[], seed=i)
                        for i in range(count)] for name, count in [('screen', 64), ('anchor', 16)]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pool = StubPool(fail_second=True)
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                series.attempt(root, 201, 1, series.BASE, series.BASE, pools, pool)
            self.assertTrue((root / 'attempts/0001/part-0.gz').exists())
            resumed = StubPool()
            pairs = series.attempt(root, 201, 1, series.BASE, series.BASE, pools, resumed)
            self.assertEqual(resumed.calls, 1)
            jobs = series.jobs(pools, 201, series.BASE, series.BASE)
            self.assertEqual(pairs, shards(root, 201, 1, series.BASE, series.BASE, jobs))
            self.assertEqual([p['family'] for p in pairs], [j[0]['family_id'] for j in jobs])
            with self.assertRaises(ValueError):
                series.attempt(root, 202, 1, series.BASE, series.BASE, pools, resumed)

    def test_ledger_resume_and_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'ledger'
            path.write_text('prior\n')
            score = dict(w=0, d=0, l=1, score=0, red=0, black=0, different=1)
            row = dict(n=201, parent=196, recipe=['fit', 'x'], sha='a'*64,
                       parent_score=score, anchor_score=score, kept=False)
            series.record(path, [row])
            before = path.read_text()
            series.record(path, [row])
            self.assertEqual(path.read_text(), before)
            bad = dict(row, n=202)
            with self.assertRaises(ValueError):
                series.record(path, [bad])

    def test_recovery_rejects_tampered_decision_and_proposal(self):
        pools = {name: [dict(family_id=f'{name}{i}', moves=[], seed=i)
                        for i in range(count)] for name, count in [('screen', 64), ('anchor', 16)]}
        class Results:
            def map(self, func, jobs, chunksize=1):
                return [dict(family=j[0]['family_id'], role=j[3], games=[
                    dict(result='1-0', moves=['a']), dict(result='1-0', moves=['b'])]) for j in jobs]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recipes = [('search', [METHODS[0]])]
            v = series.apply(series.BASE, recipes[0], {})
            pairs = series.attempt(root, 201, 1, v, series.BASE, pools, Results())
            folder = root / 'r201'
            folder.mkdir()
            (folder / 'pairs.gz').write_bytes(gzip.compress(series.encoded(pairs), mtime=0))
            p, a = series.aggregate(pairs[:64]), series.aggregate(pairs[64:])
            r = dict(n=201, parent=196, candidate=dict(id=201, v=v), recipe=['search', [METHODS[0]]],
                     cursor=1, changed=1, sha=identity(v), skipped=[], parent_score=p,
                     anchor_score=a, kept=series.accept(p, a), games=series.digest(folder / 'pairs.gz'))
            args = (root, r, 201, series.BASE, 196, 0, {series.PARENT}, recipes, {}, pools)
            self.assertEqual(series.check_round(*args), 1)
            for field, value in [('kept', not r['kept']), ('cursor', 2), ('recipe', ['fit', 'fake'])]:
                corrupt = deepcopy(r)
                corrupt[field] = value
                with self.assertRaises(ValueError):
                    series.check_round(root, corrupt, 201, series.BASE, 196, 0, {series.PARENT}, recipes, {}, pools)


    def test_schedule_order(self):
        groups = [series.FIRST_GROUP] + [f'组{i:02}' for i in range(19)]
        rows = {m + g: None for m in series.OBJECTIVES for g in groups}
        recipes = series.schedule(rows)

        def key(spec):
            kind, value = spec
            return kind, tuple(value) if isinstance(value, list) else value

        keys = [key(r) for r in recipes]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(len(keys), len(rows) + len(METHODS) + len(METHODS) * (len(METHODS) - 1) // 2)
        self.assertTrue(all(r[0] == 'fit' for r in recipes[:3]))
        self.assertEqual([r[1] for r in recipes[:3]], [m + series.FIRST_GROUP for m in series.OBJECTIVES[:3]])
        on = set(series.flags(series.BASE))
        first_search = next(r for r in recipes if r[0] == 'search')
        self.assertTrue(set(first_search[1]) <= set(series.DEPTH))
        self.assertFalse(set(first_search[1]) & on)
        fits = [r[1] for r in recipes[:100] if r[0] == 'fit']
        self.assertEqual({m for m in series.OBJECTIVES for n in fits if n.startswith(m)}, set(series.OBJECTIVES))
        searches = [r for r in recipes[:100] if r[0] == 'search']
        self.assertTrue(all(not (set(s[1]) & on) for s in searches))


if __name__ == '__main__':
    unittest.main()
