"""Fit on fixed video folds and save one out-of-fold score per object and model."""
import argparse
import csv
import hashlib
import json
import warnings

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC

from .data import ROOT, prepare
from .folds import DOCS, ROLES, check_sources, make_roles
from .four import MODES, describe
from .model import Classifier
from .train import device_name, fit

SEEDS = (17, 42, 73)


def load_plan(rows):
    with (DOCS / "folds.csv").open() as f:
        roles = {r["video"]: [r[f"fold{i}"] for i in range(1, 6)] for r in csv.DictReader(f)}
    if roles != make_roles(rows):
        raise ValueError("Frozen plan differs from deterministic split")
    return roles


def split(rows, roles, fold):
    return [[r for r in rows if roles[r["video"]][fold-1] == role] for role in ROLES]


def predict(path, mode, x, args):
    ck = torch.load(path / f"{mode}.pt", map_location="cpu", weights_only=True)
    history = json.loads((path / f"{mode}.json").read_text())
    if len(history) != args.epochs or ck["epoch"] != max(history, key=lambda r: r["macro_f1"])["epoch"]:
        raise ValueError("Checkpoint does not match selection history")
    model = Classifier(mode)
    model.load_state_dict(ck["state"])
    model.to(args.device).eval()
    with torch.inference_mode():
        return torch.cat([model(b.to(args.device).float()/255).softmax(1)[:, 1].cpu()
                          for b in x.split(args.batch)]).numpy()


def run_one(rows, data, features, roles, fold, folder, args):
    train, dev, outer = split(rows, roles, fold)
    ids = np.array([r["index"] for r in outer])
    path = folder / f"fold{fold}"
    path.mkdir()
    print(f"fold={fold} fit={len(train)} select={len(dev)} outer={len(outer)}", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        clf = LinearSVC(C=1, dual=False, random_state=42, max_iter=5000)
        clf.fit(features[[r["index"] for r in train]], [int(r["class_id"]) for r in train])
    np.savez(path / "svm.npz", w=clf.coef_, b=clf.intercept_)
    scores = {"svm": clf.decision_function(features[ids])}
    x = torch.from_numpy(data[ids]).permute(0, 3, 1, 2)
    for seed in SEEDS:
        args.seed = seed
        dest = path / str(seed)
        dest.mkdir()
        for mode in MODES:
            fit(args, mode, train, dev, data, dest)
            scores[f"{mode}_{seed}"] = predict(dest, mode, x, args)
    if any(v.shape != ids.shape or not np.isfinite(v).all() for v in scores.values()):
        raise ValueError("Invalid outer scores")
    np.savez(path / "outer.npz", indices=ids, **scores)
    print(f"fold={fold} complete", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="video_cv")
    p.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=list(range(1, 6)))
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default=device_name())
    p.set_defaults(epochs=3, batch=128)
    args = p.parse_args()
    torch.set_num_threads(4)
    rows, data = prepare()
    check_sources(rows)
    roles = load_plan(rows)
    folder = ROOT / "runs" / args.run
    folder.mkdir(exist_ok=True, parents=True)
    config = dict(device=args.device, seeds=list(SEEDS), torch=str(torch.__version__),
                  epochs=args.epochs, batch=args.batch)
    for path in [DOCS / "folds.csv", ROOT / "cache/manifest.json"]:
        config[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    meta = folder / "protocol.json"
    if meta.exists() and json.loads(meta.read_text()) != config:
        raise ValueError("Incompatible previous run")
    meta.write_text(json.dumps(config, indent=2))
    if any((folder / f"fold{f}").exists() for f in args.folds):
        p.error("Output exists. Choose unused folds or a new --run.")
    hog = folder / "features.npy"
    if not hog.exists():
        np.save(hog, np.stack([describe(x) for x in data]))
    features = np.load(hog)
    for fold in args.folds:
        run_one(rows, data, features, roles, fold, folder, args)


if __name__ == "__main__":
    main()
