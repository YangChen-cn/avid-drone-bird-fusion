import unittest

import numpy as np

from src.sensitivity import evaluate


class SensitivityTests(unittest.TestCase):
    def test_exclude_whole_source_and_keep_full_scores(self):
        rows = [dict(video=v, class_id=y, width=8/320, height=8/256)
                for v, y in [('a', 0), ('b', 1), ('b', 1), ('c', 1)]]
        preds = {"demo": [np.array([0, 0, 0, 1]), np.array([0, 1, 0, 1])]}
        result = {(r["scale"], r["excluded"]): r for r in evaluate(rows, preds)}
        self.assertEqual(result["all", "none"]["demo_drone_recall"], 50)
        self.assertEqual(result["small", "b"]["drones"], 1)
        self.assertEqual(result["small", "b"]["demo_macro_f1"], 100)
        self.assertIsNone(result["small", "a"]["demo_macro_f1"])
        self.assertIsNone(result["large", "none"]["demo_macro_f1"])
