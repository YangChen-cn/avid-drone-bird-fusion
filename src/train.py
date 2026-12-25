"""Fit and compare pilot models on the development videos only."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import ROOT, partition, prepare
from .model import Classifier


def metrics(y, pred):
    cm = np.bincount(2 * np.asarray(y) + np.asarray(pred), minlength=4).reshape(2, 2)
    if min(cm.sum(axis=1)) == 0:
        raise ValueError("Both classes required for macro-F1.")
    f1 = 2 * cm.diagonal() / (cm.sum(0) + cm.sum(1))
    return dict(macro_f1=float(f1.mean()), accuracy=float(cm.trace() / cm.sum()),
                drone_recall=float(cm[1, 1] / cm[1].sum()),
                bird_false_alarm=float(cm[0, 1] / cm[0].sum()), confusion=cm.tolist())


def device_name():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def fit(args, mode, train, dev, data, folder):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = Classifier(mode).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    count = sum(p.numel() for p in model.parameters())
    print(mode, count, "parameters", flush=True)
    best = -1
    history = []

    def batches(rows, shuffle):
        order = rng.permutation(len(rows)) if shuffle else np.arange(len(rows))
        for offset in range(0, len(order), args.batch):
            group = [rows[i] for i in order[offset:offset + args.batch]]
            x = data[[r["index"] for r in group]]
            if shuffle:
                flip = rng.random(len(x)) < 0.5
                x[flip] = x[flip, :, ::-1, :]
            x = torch.from_numpy(x).permute(0, 3, 1, 2).to(args.device).float() / 255
            y = torch.tensor([int(r["class_id"]) for r in group], device=args.device)
            yield x, y

    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        model.train()
        total = torch.zeros((), device=args.device)
        for x, y in batches(train, True):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(y)
        model.eval()
        with torch.inference_mode():
            probs = torch.cat([model(x).softmax(1)[:, 1] for x, _ in batches(dev, False)]).cpu().numpy()
        result = metrics([int(r["class_id"]) for r in dev], (probs >= 0.5).astype(int))
        result.update(epoch=epoch, loss=total.item()/len(train), seconds=round(time.monotonic()-start, 2))
        history.append(result)
        print(mode, json.dumps(result), flush=True)
        (folder / f"{mode}.json").write_text(json.dumps(history, indent=2))
        if result["macro_f1"] > best:
            best = result["macro_f1"]
            torch.save(dict(mode=mode, epoch=epoch, state={k: v.cpu() for k, v in model.state_dict().items()}),
                       folder / f"{mode}.pt")
            np.save(folder / f"{mode}_dev.npy", probs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["rgb", "ir", "fusion", "all"], default="all")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--device", default=device_name(), choices=["mps", "cuda", "cpu"])
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--limit", type=int, default=0, help="Optional per-class cap for each split")
    p.add_argument("--run", default="pilot")
    args = p.parse_args()
    if min(args.batch, args.epochs) < 1 or args.limit < 0 or Path(args.run).name != args.run or args.run in ("", ".."):
        p.error("Invalid batch, epochs, limit or run name")
    torch.set_num_threads(4)
    rows, data = prepare()
    train, dev = partition(rows)
    if args.limit:
        rng = random.Random(42)
        for group in [train, dev]:
            rng.shuffle(group)
            group[:] = [r for k in "01" for r in [a for a in group if a["class_id"] == k][:args.limit]]
    folder = ROOT / "runs" / args.run
    folder.mkdir(parents=True, exist_ok=False)
    config = dict(vars(args), torch=str(torch.__version__), split_seed=42, train_n=len(train),
                  dev_n=len(dev), dev_videos=sorted({r["video"] for r in dev}))
    print(config, flush=True)
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    np.save(folder / "dev_indices.npy", [r["index"] for r in dev])
    for mode in (["fusion", "rgb", "ir"] if args.mode == "all" else [args.mode]):
        fit(args, mode, train, dev, data, folder)


if __name__ == "__main__":
    main()
