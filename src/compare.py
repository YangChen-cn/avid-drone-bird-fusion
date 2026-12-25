"""Compare completed runs on exactly the same development rows."""
import argparse
import csv
import json
import sys

import numpy as np

from .data import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    paths = [ROOT / "runs" / run for run in parser.parse_args().runs]
    indices = np.load(paths[0] / "dev_indices.npy")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["seed", "group", "model", "macro_f1", "accuracy", "drone_recall",
                     "bird_false_alarm", "bird_as_bird", "bird_as_drone", "drone_as_bird", "drone_as_drone"])
    for path in paths:
        if not np.array_equal(indices, np.load(path / "dev_indices.npy")):
            raise ValueError("Development sets differ")
        seed = json.loads((path / "config.json").read_text())["seed"]
        for group, results in json.loads((path / "summary.json").read_text()).items():
            for model, row in results.items():
                writer.writerow([seed, group, model,
                                 *[round(row[k], 8) for k in ("macro_f1", "accuracy", "drone_recall", "bird_false_alarm")],
                                 *row["confusion"][0], *row["confusion"][1]])


if __name__ == "__main__":
    main()
