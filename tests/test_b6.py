import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from tests.frozen import require_build6

    require_build6()
    from b6 import series
    from b6.config import BASE, FIRST, LAST, PARENT
    from hl.layout import METHODS, V4, W
    from learn.model import identity
finally:
    sys.path.pop(0)


class Batch6(unittest.TestCase):
    def test_parent_identity(self):
        self.assertEqual(identity(BASE), PARENT)
        self.assertEqual(FIRST, 501)
        self.assertEqual(LAST, 600)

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

    def test_jobs_anchor_is_parent_batch(self):
        pools = dict(
            screen=[dict(family_id=f's{i}') for i in range(128)],
            anchor=[dict(family_id=f'a{i}') for i in range(32)],
        )
        candidate = list(series.BASE)
        parent = list(series.BASE)
        js = series.jobs(pools, FIRST, candidate, parent)
        self.assertEqual([j[3] for j in js[:64]], ['screen'] * 64)
        self.assertEqual([j[3] for j in js[64:]], ['anchor'] * 16)
        self.assertTrue(all(j[2] is parent for j in js[:64]))
        self.assertTrue(all(j[2] is series.BASE for j in js[64:]))
        self.assertEqual(js[0][0]['family_id'], 's0')
        js2 = series.jobs(pools, FIRST + 1, candidate, parent)
        self.assertEqual(js2[0][0]['family_id'], 's64')
        self.assertEqual(js2[-1][0]['family_id'], 'a31')

    def test_schedule_order(self):
        groups = [series.FIRST_GROUP] + [f'组{i:02}' for i in range(19)]
        rows = {m + g: None for m in series.OBJECTIVES for g in groups}
        recipes = series.schedule(rows)

        def key(spec):
            kind, value = spec
            return kind, tuple(value) if isinstance(value, list) else value

        keys = [key(r) for r in recipes]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(
            len(keys),
            len(rows) + len(METHODS) + len(METHODS) * (len(METHODS) - 1) // 2,
        )
        self.assertTrue(all(r[0] == 'fit' for r in recipes[:3]))
        self.assertEqual(
            [r[1] for r in recipes[:3]],
            [m + series.FIRST_GROUP for m in series.OBJECTIVES[:3]],
        )
        on = set(series.flags(series.BASE))
        first_search = next(r for r in recipes if r[0] == 'search')
        self.assertTrue(set(first_search[1]) <= set(series.DEPTH))
        self.assertFalse(set(first_search[1]) & on)
        fits = [r[1] for r in recipes[:100] if r[0] == 'fit']
        self.assertEqual(
            {m for m in series.OBJECTIVES for n in fits if n.startswith(m)},
            set(series.OBJECTIVES),
        )
        searches = [r for r in recipes[:100] if r[0] == 'search']
        self.assertTrue(all(not (set(s[1]) & on) for s in searches))


if __name__ == '__main__':
    unittest.main()
