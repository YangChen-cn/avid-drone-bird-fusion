"""Verify out-of-fold scores, report pooled, fold, seed, video and exclusion results."""
import argparse
import hashlib
import json

import numpy as np

from .data import ROOT, read_rows
from .folds import DOCS, scales, write_table
from .four import MODES
from .grouped import SEEDS, load_plan
from .train import metrics


def assemble(folder, rows, roles):
    config = json.loads((folder / "protocol.json").read_text())
    if config["folds.csv"] != hashlib.sha256((DOCS / "folds.csv").read_bytes()).hexdigest():
        raise ValueError("Plan has changed")
    vf = np.array([roles[r["video"]].index("outer")+1 for r in rows])
    names = ["svm"] + [f"{m}_{seed}" for m in MODES for seed in SEEDS]
    raw = {k: np.full(len(rows), np.nan) for k in names}
    for f in range(1, 6):
        with np.load(folder / f"fold{f}" / "outer.npz") as scores:
            ids = scores["indices"]
            if not np.array_equal(ids, np.flatnonzero(vf == f)):
                raise ValueError("Missing, reordered or duplicated held-out rows")
            for k in names:
                x = scores[k]
                if x.shape != ids.shape or not np.isfinite(x).all():
                    raise ValueError(f"Invalid predictions: fold {f}, {k}")
                if k != "svm" and not np.all((0 <= x) & (x <= 1)):
                    raise ValueError("CNN probability outside [0,1]")
                raw[k][ids] = x
    return vf, raw


def summarize(y, predictions, scope, scale):
    counts = np.bincount(y, minlength=2)
    values = dict(scope=scope, scale=scale, birds=counts[0], drones=counts[1])
    for name, runs in predictions.items():
        stats = [metrics(y, p) for p in runs] if counts.min() else []
        for field in ["macro_f1", "accuracy", "drone_recall", "bird_false_alarm"]:
            values[f"{name}_{field}"] = (round(100*np.mean([s[field] for s in stats]), 3)
                                         if stats else None)
    return values


def report(rows, vf, raw, dest):
    y = np.array([int(r["class_id"]) for r in rows])
    videos = np.array([r["video"] for r in rows])
    preds = {"svm": [(raw["svm"] > 0).astype(int)]}
    for m in MODES:
        preds[m] = [(raw[f"{m}_{s}"] >= 0.5).astype(int) for s in SEEDS]
    stats, by_video = [], []
    for scale, mask in scales(rows).items():
        def selected(sel):
            return {m: [p[sel] for p in ps] for m, ps in preds.items()}
        stats.append(summarize(y[mask], selected(mask), "pooled", scale))
        for f in range(1, 6):
            sel = mask & (vf == f)
            stats.append(summarize(y[sel], selected(sel), f"fold{f}", scale))
        for j, seed in enumerate(SEEDS):
            single = {m: [ps[0 if m == "svm" else j]] for m, ps in selected(mask).items()}
            stats.append(summarize(y[mask], single, f"seed{seed}", scale))
        for video in sorted(set(videos[mask])):
            sel = mask & (videos == video)
            entry = dict(video=video, fold=vf[sel][0], scale=scale, label=y[sel][0], n=sel.sum())
            for m, ps in selected(sel).items():
                entry[m + "_error_pct"] = round(100 * np.mean(np.array(ps) != y[sel]), 3)
            by_video.append(entry)
        if scale == "small":
            for video in ["DRONE_051161", "BIRD_00968"]:
                sel = mask & (videos != video)
                stats.append(summarize(y[sel], selected(sel), f"without_{video}", scale))
    dest.mkdir(parents=True, exist_ok=True)
    write_table(dest / "grouped.csv", stats)
    write_table(dest / "grouped_videos.csv", by_video)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="video_cv")
    args = p.parse_args()
    folder = ROOT / "runs" / args.run
    rows = read_rows()
    vf, raw = assemble(folder, rows, load_plan(rows))
    report(rows, vf, raw, folder)
    print(folder / "grouped.csv")


if __name__ == "__main__":
    main()
