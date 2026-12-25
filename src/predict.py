"""Inspect one held-out development object with a local best checkpoint."""
import argparse
import json
import numpy as np
import torch

from .data import ROOT, crop, read_rows
from .model import Classifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="pilot")
    parser.add_argument("--mode", default="fusion", choices=["rgb", "ir", "fusion"])
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    path = ROOT / "runs" / args.run
    indices = np.load(path / "dev_indices.npy")
    if not 0 <= args.index < len(indices):
        parser.error(f"Choose an index from 0 to {len(indices)-1}")
    row = read_rows()[indices[args.index]]
    checkpoint = torch.load(path / f"{args.mode}.pt", map_location="cpu", weights_only=True)
    model = Classifier(checkpoint["mode"])
    model.load_state_dict(checkpoint["state"])
    model.eval()
    x = torch.from_numpy(crop(row)).permute(2, 0, 1).unsqueeze(0).float() / 255
    with torch.inference_mode():
        score = model(x).softmax(1)[0, 1].item()
    print(json.dumps(dict(epoch=checkpoint["epoch"], drone_score=round(score, 5),
                          predicted=int(score >= 0.5), label=int(row["class_id"]),
                          video=row["video"], frame=row["frame"], box=row["box"]), indent=2))


if __name__ == "__main__":
    main()
