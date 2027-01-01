import unittest
from importlib.util import find_spec
from unittest.mock import patch

if find_spec("numpy") is None:
    raise unittest.SkipTest("requires requirements-learn.txt for training tests")

import numpy as np

from hl.layout import EXTRA, PRIOR, SOURCE, W, initial
from tune.aligned import PROFILES, confidence, fit


class AlignedTest(unittest.TestCase):
    def test_confidence_uses_signed_gap_and_first_move(self):
        meta = np.zeros((5, 11), dtype=np.int16)
        meta[1:, 7] = 1
        meta[:, 5] = [0, 0, 90, -90, 180]
        weights = confidence(meta)
        np.testing.assert_allclose(weights["soft"], [1, 0.5, 0.5, 1, 0.2])
        np.testing.assert_array_equal(weights["matched"], [1, 0, 0, 0, 0])

    def test_holdout_cannot_change_fit_or_material(self):
        meta = np.zeros((7, 11), dtype=np.int16)
        meta[:, 0] = [0, 0, 1, 1, 2, 8, 9]
        meta[:, 4] = 1
        meta[:, 7] = [0, 1, 0, 1, 1, 0, 0]
        x = np.zeros((len(meta), PRIOR - W + SOURCE - EXTRA))
        x[:, [200, 350, PRIOR - W + 200, PRIOR - W + 392]] = 1
        valid = np.arange(len(meta)) != 6
        batch = (0, meta, x, np.zeros(len(meta)), valid)
        base = initial()
        with patch("tune.aligned.leaf_batches", return_value=[batch]):
            models = list(fit(base, []))
            meta[[0, 1, 5, 6], 4] = -1
            repeat = list(fit(base, []))
        self.assertEqual(len(models), len(PROFILES))
        for (name, v, report), (_, other, check) in zip(models, repeat, strict=True):
            self.assertEqual(v, other)
            self.assertNotEqual(report["wdl_mse"], check["wdl_mse"])
            self.assertEqual(report["held"], 3)
            self.assertEqual(report["matched"]["held"], 2)
            self.assertEqual(report["train"], 1 if name == "aligned_end" else 3)
            changed = {i for i, (a, b) in enumerate(zip(v, base)) if a != b}
            self.assertEqual(changed, {W + 200, EXTRA + 200})
            self.assertEqual(v[W + 200], base[W + 200] + 20)
