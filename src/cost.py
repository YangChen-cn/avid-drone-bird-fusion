"""Batch-one CPU wall time from decoded frames and from classifier inputs."""
import argparse
import json
import platform
from time import perf_counter_ns

import numpy as np
import torch
from PIL import Image
from threadpoolctl import threadpool_limits

from .data import DATA, ROOT, bounds, read_rows
from .folds import write_table
from .four import MODES, describe
from .model import Classifier


def preprocess(mode, sample):
    row, rgb, ir = sample
    box = bounds(row, 320, 256)
    parts = []
    for image, colour in ((rgb, "RGB"), (ir, "L")):
        if (mode == "ir" and colour == "RGB") or (mode == "rgb" and colour == "L"):
            continue
        patch = image.crop(box).convert(colour).resize((64, 64), Image.Resampling.BILINEAR)
        parts.append(np.asarray(patch))
    patch = np.dstack(parts)
    if mode == "svm":
        return describe(patch)
    return torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).float() / 255


def classifier(mode, path):
    if mode == "svm":
        file = path / "svm.npz"
        with np.load(file) as arrays:
            w, b = arrays["w"], arrays["b"]
        def predict(x):
            return int((w @ x + b)[0] > 0)
        return predict, w.size+b.size, w.nbytes+b.nbytes, file.stat().st_size

    file = path / "17" / f"{mode}.pt"
    model = Classifier(mode).eval()
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True)["state"])
    def predict(x):
        logits = model(x) if mode == "fusion" else model.head(getattr(model, mode)(x))
        return int(logits[0, 1] >= logits[0, 0])
    params = sum(p.numel() for p in model.parameters())
    size = sum(p.numel()*p.element_size() for p in model.parameters())
    return predict, params, size, file.stat().st_size


def benchmark(path, folder):
    rows = read_rows()
    models = {m: classifier(m, path) for m in ("svm", *MODES)}
    with np.load(path / "outer.npz") as saved:
        ids = saved["indices"]
        pick = np.random.default_rng(42).choice(len(ids), 550, replace=False)
        expected = {m: (saved["svm"][pick] > 0 if m == "svm" else saved[m+"_17"][pick] >= .5)
                    for m in models}
    samples = []
    for i in ids[pick]:
        row = rows[i]
        with Image.open(DATA / row["rgb"]) as rgb, Image.open(DATA / row["ir"]) as ir:
            samples.append((row, rgb.copy(), ir.copy()))
    inputs = {m: [preprocess(m, s) for s in samples] for m in models}
    for m, (predict, *_) in models.items():
        if not np.array_equal([predict(x) for x in inputs[m]], expected[m]):
            raise ValueError(f"{m}: CPU predictions disagree with saved scores")
    results = []
    order = list(models)
    for rep in range(1, 4):
        for stage in ("ready", "full"):
            for i, sample in enumerate(samples):
                start = (i + rep) % len(order)
                for mode in order[start:]+order[:start]:
                    predict = models[mode][0]
                    x = inputs[mode][i]
                    before = perf_counter_ns()
                    pred = predict(preprocess(mode, sample)) if stage == "full" else predict(x)
                    delta = perf_counter_ns() - before
                    if pred != expected[mode][i]:
                        raise ValueError("Inconsistent prediction")
                    if i >= 50:
                        results.append(dict(repeat=rep, stage=stage, method=mode,
                                            row=int(ids[pick[i]]), ns=delta))
    summary = []
    for mode, (_, count, size, actual) in models.items():
        for rep in (0, 1, 2, 3):
            info = dict(method=mode, repeat=rep or "pooled", params=count,
                        parameter_bytes=size, file_bytes=actual)
            for stage in ("ready", "full"):
                values = [r["ns"]/1000 for r in results if r["method"] == mode and
                          r["stage"] == stage and (not rep or r["repeat"] == rep)]
                for q in (50, 95):
                    info[f"{stage}_p{q}_us"] = round(float(np.percentile(values, q)), 3)
            summary.append(info)
    folder.mkdir(parents=True, exist_ok=False)
    write_table(folder / "timings.csv", results)
    write_table(folder / "cost.csv", summary)
    (folder / "environment.json").write_text(json.dumps(dict(
        machine=platform.machine(), platform=platform.platform(), python=platform.python_version(),
        torch=str(torch.__version__), threads=torch.get_num_threads(), numpy=np.__version__)))
    for r in summary:
        if r["repeat"] == "pooled":
            print(r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="video_cv")
    parser.add_argument("--out", default="cost_v1")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1), torch.inference_mode():
        benchmark(ROOT / "runs" / args.run / "fold1", ROOT / "runs" / args.out)


if __name__ == "__main__":
    main()
