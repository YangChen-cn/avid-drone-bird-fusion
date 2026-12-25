"""Summarise the best checkpoint of each run, plus two non-neural controls."""
import argparse
import csv
import json

import numpy as np

from .data import ROOT, partition, read_rows
from .train import metrics


def size_baseline(train, dev):
    # One-dimensional logistic regression. Fit standardisation on train only.
    def sizes(rows):
        return np.array([(float(r["width"])*320 * float(r["height"])*256)**0.5 for r in rows])
    a, b = sizes(train), sizes(dev)
    def design(x):
        return np.column_stack([np.ones(len(x)), (x - a.mean()) / max(a.std(), 1e-8)])
    x = design(a)
    y = np.array([int(r["class_id"]) for r in train])
    beta = np.zeros(2)
    for _ in range(200):
        p = 1 / (1 + np.exp(-np.clip(x @ beta, -40, 40)))
        beta -= 0.2 * (x.T @ (p-y)) / len(y)
    return (design(b) @ beta >= 0).astype(int)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="pilot")
    path = ROOT / "runs" / parser.parse_args().run
    rows = read_rows()
    dev = [rows[i] for i in np.load(path / "dev_indices.npy")]
    y = np.array([int(r["class_id"]) for r in dev])
    scores = {k: np.load(path / f"{k}_dev.npy") for k in ["rgb", "ir", "fusion"]
              if (path / f"{k}_dev.npy").exists()}
    if not scores:
        parser.error("No checkpoint yet")
    if "rgb" in scores and "ir" in scores:
        scores["mean"] = (scores["rgb"] + scores["ir"]) / 2
    preds = {k: (v >= 0.5).astype(int) for k, v in scores.items()}
    if not json.loads((path / "config.json").read_text())["limit"]:
        train, _ = partition(rows)
        preds["size"] = size_baseline(train, dev)
    side = np.sqrt([float(r["width"])*320*float(r["height"])*256 for r in dev])
    summary = {}
    for name, mask in [("all", side > 0), ("8_to_lt16", (side >= 8) & (side < 16))]:
        if len(np.unique(y[mask])) == 2:
            summary[name] = {k: metrics(y[mask], p[mask]) for k, p in preds.items()}
    videos = np.array([r["video"] for r in dev])
    with (path / "videos.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "class_id", "objects"] + list(preds))
        for v in sorted(set(videos)):
            mask = videos == v
            w.writerow([v, y[mask][0], int(mask.sum())] +
                       [round(float((p[mask] == y[mask]).mean()), 5) for p in preds.values()])
    text = json.dumps(summary, indent=2)
    (path / "summary.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
