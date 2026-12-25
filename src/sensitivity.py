"""Video support and fixed-prediction deletion diagnostics for the development set."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .data import ROOT, partition, prepare
from .four import MODES, describe, read_scores, scale_masks
from .train import metrics


def evaluate(rows, predictions):
    """Drop one source at a time for scoring only. Never refit or reselect."""
    videos = np.array([r["video"] for r in rows])
    y = np.array([int(r["class_id"]) for r in rows])
    side = np.sqrt([float(r["width"]) * 320 * float(r["height"]) * 256 for r in rows])
    for group, mask in scale_masks(side).items():
        for excluded in ["", *np.unique(videos[mask])]:
            keep = mask & (videos != excluded)
            counts = np.bincount(y[keep], minlength=2)
            record = dict(scale=group, excluded=excluded or "none",
                          birds=counts[0], drones=counts[1],
                          bird_videos=len(set(videos[keep & (y == 0)])),
                          drone_videos=len(set(videos[keep & (y == 1)])))
            for name, runs in predictions.items():
                for key in ("macro_f1", "drone_recall", "bird_false_alarm"):
                    value = None
                    if counts.min() > 0:
                        value = round(100 * np.mean([metrics(y[keep], p[keep])[key]
                                                     for p in runs]), 2)
                    record[f"{name}_{key}"] = value
            yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svm", type=Path, default=ROOT / "runs/four_methods/svm.npz")
    parser.add_argument("--runs", nargs="+", default=["pilot", "pilot42", "pilot73"])
    parser.add_argument("--output", type=Path, default=ROOT / "runs/sensitivity.csv")
    args = parser.parse_args()
    rows, data = prepare()
    _, dev = partition(rows)
    indices = np.array([r["index"] for r in dev])
    saved = [read_scores(ROOT / "runs" / n, indices) for n in args.runs]
    if len({s for s, _ in saved}) != len(saved):
        parser.error("Duplicate seed")
    with np.load(args.svm) as svm:
        x = np.stack([describe(data[i]) for i in indices])
        margin = (x @ svm["w"].T + svm["b"]).ravel()
    predictions = {"svm": [(margin > 0).astype(int)]}
    predictions.update({mode: [p[mode] for _, p in saved] for mode in MODES})
    records = list(evaluate(dev, predictions))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(len(records), "rows written to", args.output)


if __name__ == "__main__":
    main()
