"""Fit dual HOG + linear SVM and compare with saved CNN development scores."""
import argparse
import csv
import json
import warnings

import numpy as np
from skimage.feature import hog
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC

from .data import ROOT, partition, prepare
from .model import Classifier
from .train import metrics

MODES = ("rgb", "ir", "fusion")


def describe(x):
    """One 64 x 64 x 4 uint8 crop -> two 324-element descriptors."""
    settings = dict(orientations=9, pixels_per_cell=(16, 16),
                    cells_per_block=(2, 2), block_norm="L2-Hys")
    rgb = hog(x[:, :, :3], channel_axis=-1, **settings)
    ir = hog(x[:, :, 3], channel_axis=None, **settings)
    return np.concatenate((rgb, ir)).astype(np.float32)


def scale_masks(side):
    return {"large": side >= 16, "medium": (side >= 12) & (side < 16),
            "small": side < 12, "all": np.ones(len(side), dtype=bool)}


def read_scores(folder, indices):
    config = json.loads((folder / "config.json").read_text())
    if config["limit"] or not np.array_equal(np.load(folder / "dev_indices.npy"), indices):
        raise ValueError(f"{folder.name}: expected full development set in the same order")
    preds = {}
    for mode in MODES:
        score = np.load(folder / f"{mode}_dev.npy")
        if score.shape != indices.shape or not np.all((score >= 0) & (score <= 1)):
            raise ValueError(f"Invalid {mode} scores in {folder.name}")
        preds[mode] = (score >= 0.5).astype(int)
    return config["seed"], preds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument("--svm-only", action="store_true")
    opt.add_argument("--runs", nargs="+", default=["pilot", "pilot42", "pilot73"])
    args = parser.parse_args()
    rows, data = prepare()
    train, dev = partition(rows)
    indices = np.array([r["index"] for r in dev])
    saved = [] if args.svm_only else [read_scores(ROOT / "runs" / n, indices) for n in args.runs]
    if len({seed for seed, _ in saved}) != len(saved):
        parser.error("Use different training seeds for the CNN runs")
    print("Extracting HOG for the fitting and development sets...", flush=True)
    x = np.stack([describe(data[r["index"]]) for r in train])
    y = np.array([int(r["class_id"]) for r in train])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        svm = LinearSVC(C=1.0, dual=False, random_state=42, max_iter=5000).fit(x, y)
    t = np.array([int(r["class_id"]) for r in dev])
    side = np.sqrt([float(r["width"]) * 320 * float(r["height"]) * 256 for r in dev])
    predictions = {"svm": [svm.predict(np.stack([describe(data[i]) for i in indices]))]}
    counts = {"svm": svm.coef_.size + svm.intercept_.size}
    if saved:
        for mode in MODES:
            counts[mode] = sum(p.numel() for p in Classifier(mode).parameters() if p.requires_grad)
            predictions[mode] = [scores[mode] for _, scores in saved]

    folder = ROOT / "runs" / ("svm_baseline" if args.svm_only else "four_methods")
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "svm.npz", w=svm.coef_, b=svm.intercept_)
    (folder / "seeds.json").write_text(json.dumps([s for s, _ in saved]))
    with (folder / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["scale", "birds", "drones", "method", "params", "macro_f1",
                         "accuracy", "recall", "bird_false_alarm"])
        for label, mask in scale_masks(side).items():
            for method, preds in predictions.items():
                scores = [metrics(t[mask], p[mask]) for p in preds]
                values = [round(100 * np.mean([m[k] for m in scores]), 2)
                          for k in ("macro_f1", "accuracy", "drone_recall", "bird_false_alarm")]
                writer.writerow([label, *np.bincount(t[mask]), method, counts[method], *values])
                print(f"{label:6} {method:6} parameters={counts[method]:5} macro-F1={values[0]:.2f}%")
    print(folder / "comparison.csv")


if __name__ == "__main__":
    main()
