"""Map one annotated object to paired tensors. Never use a path as a feature."""
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "AVID"


def read_rows(split="train"):
    path = ROOT / "research" / f"{split}_objects.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} missing. Run python research/audit.py first.")
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def partition(rows, seed=42):
    """Stratify AVID's single-class videos. Split before any subsampling."""
    labels = {}
    for r in rows:
        v, y = r["video"], int(r["class_id"])
        if r["split"] != "train" or labels.setdefault(v, y) != y:
            raise ValueError("Expected single-class training videos only.")
    rng = random.Random(seed)
    dev = set()
    for y in [0, 1]:
        videos = sorted(v for v in labels if labels[v] == y)
        if len(videos) < 2:
            raise ValueError("Need at least two videos per class.")
        dev.update(rng.sample(videos, max(1, round(len(videos) * 0.2))))
    return [[r for r in rows if (r["video"] in dev) == flag] for flag in (False, True)]


def bounds(row, w, h, margin=2.0):
    side = max(1, round(max(float(row["width"]) * w, float(row["height"]) * h) * margin))
    x = round(float(row["xc"]) * w - side / 2)
    y = round(float(row["yc"]) * h - side / 2)
    return x, y, x + side, y + side


def crop(row, root=DATA):
    parts = []
    for key, mode in [("rgb", "RGB"), ("ir", "L")]:
        with Image.open(root / row[key]) as im:
            if im.size != (320, 256):
                raise ValueError(f"Unexpected resolution for {row[key]}")
            # PIL pads out-of-frame pixels with zero. Both streams share one box.
            patch = im.crop(bounds(row, *im.size)).convert(mode)
            parts.append(np.asarray(patch.resize((64, 64), Image.Resampling.BILINEAR)))
    return np.dstack(parts)


def prepare():
    """Build a uint8 cache for train only. Bind it to the exact manifest."""
    import hashlib
    import json

    rows = read_rows()
    folder = ROOT / "cache"
    folder.mkdir(exist_ok=True)
    path = folder / "train.npy"
    meta = folder / "manifest.json"
    signature = {"recipe": "square2x-64-bilinear-v1", "count": len(rows),
                 "index": hashlib.sha256((ROOT / "research/train_objects.csv").read_bytes()).hexdigest()}
    if not path.exists() or not meta.exists() or json.loads(meta.read_text()) != signature:
        tmp = path.with_suffix(".tmp")
        arr = np.lib.format.open_memmap(tmp, "w+", dtype=np.uint8, shape=(len(rows), 64, 64, 4))
        for i, row in enumerate(rows):
            arr[i] = crop(row)
            if i % 4000 == 0:
                print(f"Crops: {i}/{len(rows)}", flush=True)
        del arr
        tmp.replace(path)
        meta.write_text(json.dumps(signature, indent=2))
    for i, row in enumerate(rows):
        row["index"] = i
    return rows, np.load(path, mmap_mode="r")


if __name__ == "__main__":
    print(prepare()[1].shape)
