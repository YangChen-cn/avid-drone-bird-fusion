import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.four import MODES, describe, read_scores, scale_masks


class FourMethodTests(unittest.TestCase):
    def test_hog_streams_and_count(self):
        x = np.random.default_rng(42).integers(0, 256, (64, 64, 4), dtype=np.uint8)
        both = describe(x)
        self.assertEqual(both.size + 1, 649)
        x[:, :, 3] = 0
        rgb = describe(x)
        np.testing.assert_array_equal(both[:324], rgb[:324])
        self.assertTrue(both[324:].any())
        self.assertFalse(rgb[324:].any())

    def test_scale_boundaries(self):
        groups = scale_masks(np.array([11.99, 12, 15.99, 16]))
        np.testing.assert_array_equal(groups["small"], [1, 0, 0, 0])
        np.testing.assert_array_equal(groups["medium"], [0, 1, 1, 0])
        np.testing.assert_array_equal(groups["large"], [0, 0, 0, 1])

    def test_alignment_and_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "config.json").write_text(json.dumps(dict(seed=73, limit=0)))
            ids = np.array([4, 7, 8])
            np.save(folder / "dev_indices.npy", ids)
            for mode in MODES:
                np.save(folder / f"{mode}_dev.npy", [0.2, 0.5, 0.9])
            seed, result = read_scores(folder, ids)
            self.assertEqual(seed, 73)
            np.testing.assert_array_equal(result["fusion"], [0, 1, 1])
            with self.assertRaises(ValueError):
                read_scores(folder, ids[::-1])
            np.save(folder / "ir_dev.npy", [np.nan, 0, 1])
            with self.assertRaises(ValueError):
                read_scores(folder, ids)
