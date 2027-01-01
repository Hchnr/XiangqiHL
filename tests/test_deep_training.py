import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from importlib.util import find_spec

if find_spec("numpy") is None:
    raise unittest.SkipTest("requires requirements-learn.txt for tensor tests")

import numpy as np

# unittest discovery and direct execution put tests/ ahead of the repository,
# where tests/deep.py would otherwise shadow the production deep package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from bench.archive import digest
    from deep.training import validate_coverage
finally:
    sys.path.pop(0)


class TrainingCoverage(unittest.TestCase):
    def test_verified_games_without_eligible_rows_and_missing_rows(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            openings = [{"family_id": f"family-{i}"} for i in range(4)]
            (root / "pools.json").write_text(json.dumps({"train": openings}))
            inputs = [{}, {}]
            for n in range(2):
                records = []
                for i in range(n * 2, n * 2 + 2):
                    # Game 1 has no labels; game 2 has a filtered score.
                    labels = [] if i == 1 else [
                        [0, "phase", 1, 4, [[2000 if i == 2 else 50, ["a0a1"], True]]]
                    ]
                    records.append(dict(index=i, family=f"family-{i}", moves=["a0a1"], labels=labels))
                path = root / f"train-{n:02}.gz"
                path.write_bytes(gzip.compress(json.dumps(records).encode()))
                inputs[n][path.name] = digest(path)
                (root / f"checked-{n}.json").write_text(json.dumps({"inputs": inputs[n]}))
            meta = np.array([[0, 0], [3, 0]])
            self.assertEqual(validate_coverage(root, meta, 2, 2), 2)
            with self.assertRaises(AssertionError):
                validate_coverage(root, meta[:1], 2, 2)
            with self.assertRaises(AssertionError):
                validate_coverage(root, np.array([[0, 0], [2, 0], [3, 0]]), 2, 2)
            (root / "train-00.gz").write_bytes(b"tampered")
            with self.assertRaises(AssertionError):
                validate_coverage(root, meta, 2, 2)


if __name__ == "__main__":
    unittest.main()
