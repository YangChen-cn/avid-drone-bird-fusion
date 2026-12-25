"""Replay held-out decisions on CPU and audit the saved selection records."""
import argparse
import json

import numpy as np
import torch

from .data import ROOT, prepare
from .folds import write_table
from .four import MODES
from .grouped import SEEDS, load_plan, predict, split
from .train import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="video_cv")
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=list(range(1, 6)))
    args = parser.parse_args()
    folder = ROOT / "runs" / args.run
    cfg = json.loads((folder / "protocol.json").read_text())
    args.device, args.batch, args.epochs = "cpu", cfg["batch"], cfg["epochs"]
    torch.set_num_threads(3)
    rows, data = prepare()
    roles = load_plan(rows)
    hog = np.load(folder / "features.npy", mmap_mode="r")
    for fold in args.folds:
        path = folder / f"fold{fold}"
        records = []
        _, dev, outer = split(rows, roles, fold)
        y = np.array([int(r["class_id"]) for r in dev])
        idx = np.array([r["index"] for r in outer])
        x = torch.from_numpy(data[idx]).permute(0, 3, 1, 2)
        with np.load(path / "outer.npz") as saved, np.load(path / "svm.npz") as svm:
            if not np.array_equal(idx, saved["indices"]):
                raise ValueError("Index mismatch")
            margin = (hog[idx] @ svm["w"].T + svm["b"]).ravel()
            np.testing.assert_allclose(margin, saved["svm"], atol=1e-7)
            if not np.array_equal(margin > 0, saved["svm"] > 0):
                raise ValueError("Linear SVM replay mismatch")
            for seed in SEEDS:
                dest = path / str(seed)
                for mode in MODES:
                    history = json.loads((dest / f"{mode}.json").read_text())
                    best = max(history, key=lambda e: e["macro_f1"])
                    dev_scores = np.load(dest / f"{mode}_dev.npy")
                    check = metrics(y, (dev_scores >= 0.5).astype(int))
                    if check["confusion"] != best["confusion"]:
                        raise ValueError("Selected epoch does not match saved dev predictions")
                    replay = predict(dest, mode, x, args)
                    scores = saved[f"{mode}_{seed}"]
                    np.testing.assert_allclose(replay, scores, atol=1e-4, rtol=0)
                    records.append(dict(fold=fold, mode=mode, seed=seed, epoch=best["epoch"],
                                        outer_n=len(idx), max_difference=float(abs(replay - scores).max()),
                                        changed=int(((replay >= .5) != (scores >= .5)).sum())))
        write_table(path / "replay.csv", records)
        print("Fold", fold, "changed decisions", sum(r["changed"] for r in records))


if __name__ == "__main__":
    main()
