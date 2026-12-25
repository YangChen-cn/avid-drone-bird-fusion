"""Freeze train-only folds before scoring. IDs, not objects, are stratified."""
import csv
import hashlib
from collections import defaultdict

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .data import ROOT, partition, read_rows
from .four import scale_masks

DOCS = ROOT / "docs"
ROLES = ("fit", "select", "outer")


def make_roles(rows):
    classes = {}
    for r in rows:
        v = r["video"]
        if r["split"] != "train" or classes.setdefault(v, r["class_id"]) != r["class_id"]:
            raise ValueError("Expected single-class train videos")
    ids = np.array(sorted(classes))
    labels = [classes[v] for v in ids]
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    roles = {v: [] for v in ids}
    for _, held in kfold.split(ids, labels):
        outer = set(ids[held])
        _, dev = partition([r for r in rows if r["video"] not in outer])
        select = {r["video"] for r in dev}
        for v in ids:
            roles[v].append("outer" if v in outer else "select" if v in select else "fit")
    return roles


def scales(rows):
    return scale_masks(np.sqrt([float(r["width"]) * 320 * float(r["height"]) * 256
                                for r in rows]))


def write_table(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def check_sources(rows):
    hashes = defaultdict(set)
    files = {r[k] for r in rows for k in ("rgb", "ir")}
    for line in (ROOT / "research/images.sha256").read_text().splitlines():
        digest, path = line.split()
        if path in files:
            hashes[digest].add(path.split("/")[-2])
            files.remove(path)
    if files or any(len(v) != 1 for v in hashes.values()):
        raise ValueError("Missing hashes or identical images across video IDs")


def main():
    rows = read_rows()
    check_sources(rows)
    roles = make_roles(rows)
    plan = [dict(video=v, **{f"fold{i}": a for i, a in enumerate(actions, 1)})
            for v, actions in roles.items()]
    write_table(DOCS / "folds.csv", plan)
    summary = []
    for f in range(5):
        for role in ROLES:
            subset = [r for r in rows if roles[r["video"]][f] == role]
            y = np.array([int(r["class_id"]) for r in subset])
            vids = np.array([r["video"] for r in subset])
            for scale, mask in scales(subset).items():
                record = dict(fold=f+1, role=role, scale=scale)
                for k, name in enumerate(("bird", "drone")):
                    sel = mask & (y == k)
                    record[name + "_videos"] = len(set(vids[sel]))
                    record[name + "_boxes"] = sel.sum()
                summary.append(record)
    write_table(DOCS / "fold_coverage.csv", summary)
    print(hashlib.sha256((DOCS / "folds.csv").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
