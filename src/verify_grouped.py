"""Cross-check the grouped report with scikit-learn and audit raw timing records."""
import argparse
import csv

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from .data import ROOT, read_rows
from .folds import scales, write_table
from .four import MODES
from .grouped import SEEDS, load_plan
from .grouped_results import assemble


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify_scores(folder):
    rows = read_rows()
    folds, raw = assemble(folder, rows, load_plan(rows))
    y = np.array([int(r["class_id"]) for r in rows])
    videos = np.array([r["video"] for r in rows])
    groups = scales(rows)
    replay = []
    for f in range(1, 6):
        records = read(folder / f"fold{f}" / "replay.csv")
        expected = {(m, seed) for m in MODES for seed in SEEDS}
        actual = {(r["mode"], int(r["seed"])) for r in records}
        if len(records) != len(expected) or actual != expected:
            raise ValueError(f"Incomplete replay for fold {f}")
        if any(int(r["fold"]) != f or int(r["outer_n"]) != (folds == f).sum()
               or int(r["changed"]) for r in records):
            raise ValueError(f"Replay mismatch for fold {f}")
        replay.extend(records)

    stats = read(folder / "grouped.csv")
    scopes = ["pooled", *(f"fold{i}" for i in range(1, 6)), *(f"seed{s}" for s in SEEDS)]
    expected = {(s, g) for g in groups for s in scopes}
    expected.update({("without_DRONE_051161", "small"), ("without_BIRD_00968", "small")})
    if len(stats) != len(expected) or {(r["scope"], r["scale"]) for r in stats} != expected:
        raise ValueError("Missing or duplicate report rows")
    fields = ["macro_f1", "accuracy", "drone_recall", "bird_false_alarm"]
    for row in stats:
        scope = row["scope"]
        mask = groups[row["scale"]].copy()
        if scope.startswith("fold"):
            mask &= folds == int(scope[4:])
        if scope.startswith("without_"):
            mask &= videos != scope.removeprefix("without_")
        seeds = [int(scope[4:])] if scope.startswith("seed") else SEEDS
        truth = y[mask]
        np.testing.assert_array_equal(np.bincount(truth, minlength=2),
                                      [int(row["birds"]), int(row["drones"])])
        for method in ("svm", *MODES):
            metrics = []
            for seed in seeds:
                pred = raw["svm"] > 0 if method == "svm" else raw[f"{method}_{seed}"] >= .5
                (tn, fp), (fn, tp) = confusion_matrix(truth, pred[mask], labels=[0, 1])
                metrics.append([f1_score(truth, pred[mask], average="macro"),
                                (tn+tp)/len(truth), tp/(fn+tp), fp/(fp+tn)])
            stored = [float(row[f"{method}_{k}"]) for k in fields]
            np.testing.assert_allclose(np.mean(metrics, axis=0)*100, stored, atol=.000501, rtol=0)
    write_table(folder / "replays.csv", replay)
    print(f"Verified {len(stats)*len(fields)*(1+len(MODES))} scores and {len(replay)} replays")


def verify_cost(folder):
    readings = read(folder / "timings.csv")
    summary = read(folder / "cost.csv")
    expected = {(m, r) for m in ("svm", *MODES) for r in ("pooled", "1", "2", "3")}
    if len(readings) != 12000 or len(summary) != len(expected):
        raise ValueError("Unexpected number of measurements or summaries")
    reference = None
    for row in summary:
        method, rep = row["method"], row["repeat"]
        expected.remove((method, rep))
        for stage in ("ready", "full"):
            selected = [r for r in readings if r["method"] == method and r["stage"] == stage
                        and rep in ("pooled", r["repeat"])]
            if rep != "pooled":
                ids = [r["row"] for r in selected]
                if reference is None:
                    reference = ids
                if ids != reference or len(ids) != 500 or len(set(ids)) != 500:
                    raise ValueError("Different timing samples")
            times = [int(r["ns"]) for r in selected]
            for q in (50, 95):
                value = float(row[f"{stage}_p{q}_us"])
                np.testing.assert_allclose(np.percentile(times, q)/1000, value, atol=.000501, rtol=0)
    print(f"Verified {len(readings)} timing records and {len(summary)*4} percentiles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="video_cv")
    parser.add_argument("--cost")
    args = parser.parse_args()
    verify_scores(ROOT / "runs" / args.run)
    if args.cost:
        verify_cost(ROOT / "runs" / args.cost)
