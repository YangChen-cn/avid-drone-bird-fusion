import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.cost import preprocess
from src.data import crop
from src.folds import make_roles
from src.four import describe
from src.grouped import split
from src.grouped_results import summarize
from PIL import Image


class GroupedTests(unittest.TestCase):
    def test_video_separation(self):
        rows = [dict(video=f"v{v}", class_id=str(v % 2), split="train")
                for v in range(20) for _ in range(3)]
        roles = make_roles(rows)
        self.assertEqual(roles, make_roles(rows[::-1]))
        for assignment in roles.values():
            self.assertEqual(assignment.count("outer"), 1)
        for fold in range(1, 6):
            groups = split(rows, roles, fold)
            vids = [{r["video"] for r in group} for group in groups]
            self.assertEqual(sum(map(len, vids)), 20)
            self.assertEqual(len(set.union(*vids)), 20)
            for group in groups:
                self.assertEqual({r["class_id"] for r in group}, {"0", "1"})
        with self.assertRaises(ValueError):
            make_roles(rows + [dict(rows[0], split="val")])

    def test_seed_metric_mean_and_missing_class(self):
        preds = {"cnn": [np.array([1, 0]), np.array([0, 1])]}
        self.assertEqual(summarize(np.array([0, 1]), preds, "test", "all")["cnn_macro_f1"], 50)
        self.assertIsNone(summarize(np.array([1, 1]), preds, "test", "all")["cnn_macro_f1"])

    def test_benchmark_inputs_match_training_crops(self):
        rng = np.random.default_rng(17)
        row = dict(width=.05, height=.08, xc=.02, yc=.4, rgb="r.png", ir="i.png")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = [Image.fromarray(rng.integers(0, 256, (256, 320, 3), dtype=np.uint8))
                      for _ in range(2)]
            for key, im in zip(("rgb", "ir"), images):
                im.save(root / row[key])
            ref = crop(row, root)
            x = torch.from_numpy(ref).permute(2, 0, 1).unsqueeze(0).float()/255
            sample = (row, *images)
            for mode, expected in [("rgb", x[:, :3]), ("ir", x[:, 3:]), ("fusion", x)]:
                torch.testing.assert_close(preprocess(mode, sample), expected)
            np.testing.assert_array_equal(preprocess("svm", sample), describe(ref))
