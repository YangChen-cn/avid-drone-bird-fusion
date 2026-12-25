import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data import bounds, crop, partition
from src.train import metrics
from src.model import Classifier


class PipelineTests(unittest.TestCase):
    def test_video_split(self):
        rows = [dict(video=f"{k}-{i}", class_id=k, split="train")
                for k in range(2) for i in range(10) for _ in range(3)]
        train, dev = partition(rows)
        self.assertEqual((train, dev), tuple(partition(rows)))
        self.assertEqual(len(dev), 12)
        self.assertFalse({r["video"] for r in train} & {r["video"] for r in dev})
        with self.assertRaises(ValueError):
            partition(rows + [dict(rows[0], split="val")])

    def test_crop(self):
        row = dict(width=10/320, height=8/256, xc=0.5, yc=0.5, rgb="a.png", ir="b.png")
        self.assertEqual(bounds(row, 320, 256), (150, 118, 170, 138))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new("RGB", (320, 256), (1, 2, 3)).save(root / "a.png")
            Image.new("L", (320, 256), 99).save(root / "b.png")
            x = crop(row, root)
            self.assertEqual(x.shape, (64, 64, 4))
            self.assertEqual(x[0, 0].tolist(), [1, 2, 3, 99])
            self.assertFalse(crop(dict(row, xc=0), root)[0, 0].any())

    def test_metrics(self):
        m = metrics([0, 0, 1, 1], [0, 1, 1, 1])
        self.assertEqual(m["confusion"], [[1, 1], [0, 2]])
        self.assertAlmostEqual(m["macro_f1"], (2/3 + 4/5)/2)
        self.assertEqual(m["bird_false_alarm"], .5)

    def test_modality_isolation(self):
        x = torch.rand(2, 4, 64, 64)
        for mode in ("rgb", "ir", "fusion"):
            net = Classifier(mode).eval()
            self.assertEqual(tuple(net(x).shape), (2, 2))
            if mode != "fusion":
                other = x.clone()
                other[:, 3:] = 0 if mode == "rgb" else x[:, 3:]
                if mode == "ir":
                    other[:, :3] = 0
                torch.testing.assert_close(net(x), net(other))
            else:
                net(x).sum().backward()
                for block in (net.rgb, net.ir, net.gate):
                    self.assertGreater(next(block.parameters()).grad.abs().sum().item(), 0)
