"""Compare two systems synthesized from exactly the same texts and semantic codes."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np


def read(path):
    systems = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["text_id"], int(row["seed"])
            bucket = systems[row["model"]]
            if key in bucket:
                raise ValueError(f"Duplicate pair {key}")
            bucket[key] = row
    return systems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path(__file__).resolve().parents[1] / "docs/r3-same-text.csv")
    parser.add_argument("--base", default="R3")
    parser.add_argument("--other", default="H8")
    parser.add_argument("--split", choices=["story", "studio", "all"], default="all")
    opt = parser.parse_args()
    systems = read(opt.csv)
    if any(tag not in systems for tag in (opt.base, opt.other)):
        parser.error(f"Select two of {list(systems)}")
    a, b = systems[opt.base], systems[opt.other]
    if set(a) != set(b) or any(a[k]["split"] != b[k]["split"] for k in a):
        raise ValueError("Unmatched examples")
    seeds = sorted({seed for name, seed in a})
    rng = np.random.default_rng(176)
    cols, fields = [], []
    domains = ["story", "studio"] if opt.split == "all" else [opt.split]
    for split in domains:
        ids = sorted({name for (name, _), row in a.items() if row["split"] == split})
        if not ids:
            raise ValueError(f"Empty split {split}")
        cols.append(rng.integers(len(ids), size=(10000, len(ids))) + len(fields))
        fields.extend(ids)
    keys = [(i, seed) for i in fields for seed in seeds]
    sample = np.concatenate(cols, axis=1)
    print(f"{opt.base} -> {opt.other}, {len(fields)} texts x {len(seeds)} seeds")
    print("metric         base      other    difference   95% paired interval")
    metrics = ["same_cam", "we_pair", "f0_mae", "f0_bias", "mel_rmse", "abs_dur",
               "voiced_diff", "res95", "hnr", "jitter", "shimmer", "mos", "edits"]
    contours = ("last_diff", "last_err", "median_diff", "span_diff", "end_diff", "end_err", "rise_diff", "rise_err",
                "line_corr", "line_mae", "tail_corr", "tail_mae", "whisper")
    metrics.extend(field for field in contours if field in a[keys[0]])
    for metric in metrics:
        data = np.array([[float(g[key][metric]) for key in keys] for g in (a, b)])
        if not np.isfinite(data).all():
            raise ValueError(f"Bad value in {metric}")
        factor = len(keys) if metric in ("edits", "whisper") else 1
        x, y = data.mean(axis=1) * factor
        diffs = (data[1] - data[0]).reshape(len(fields), len(seeds)).mean(axis=1)
        lo, hi = np.percentile(diffs[sample].mean(axis=1) * factor, [2.5, 97.5])
        print(f"{metric:12} {x:8.4f} {y:9.4f} {y-x:+10.4f}   [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main()
