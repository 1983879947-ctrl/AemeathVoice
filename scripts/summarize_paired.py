"""Recompute paired R3 summaries from the published CSV, without model weights."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np


def load(path):
    groups = defaultdict(dict)
    prompts = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["text_id"], int(row["seed"])
            group = groups[row["label"]]
            if key in group or prompts.setdefault(key[0], row["text"]) != row["text"]:
                raise ValueError(f"Duplicate or inconsistent example {key}")
            group[key] = row
    if len(groups) < 2:
        raise ValueError("At least two systems are required")
    return groups


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    project = Path(__file__).resolve().parents[1]
    ap.add_argument("csv", type=Path, nargs="?", default=project / "docs/r3-paired.csv")
    ap.add_argument("--reference", default="r2", help="Label to compare against")
    args = ap.parse_args()
    data = load(args.csv)
    if args.reference not in data:
        ap.error(f"Missing reference. Choose from {list(data)}")
    baseline = args.reference
    reference = data[baseline]
    names = sorted({name for name, _ in reference})
    seeds = sorted({seed for _, seed in reference})
    keys = [(name, seed) for name in names for seed in seeds]
    if any(set(group) != set(keys) for group in data.values()):
        raise ValueError("All systems need the same texts and seeds")
    print(f"{len(names)} texts x {len(seeds)} seeds. Intervals resample whole texts.")
    draw = np.random.default_rng(983).integers(len(names), size=(10000, len(names)))
    for label, system in data.items():
        if label == baseline:
            continue
        print(f"\n{baseline} vs {label}")
        print("metric     base     model    delta    95% CI of delta     higher/lower texts")
        metrics = ["cos", "studio", "mos", "res95", "hnr", "jitter", "shimmer", "lufs", "sense", "asr"]
        optional = ("we_val", "we_studio_val", "err155", "delta2", "db_13500", "db_14000")
        metrics.extend(m for m in optional if m in reference[keys[0]])
        for metric in metrics:
            values = np.array([[float(g[k][metric]) for k in keys] for g in (reference, system)])
            factor = len(keys) if metric in ("sense", "asr") else 1
            x, y = values.mean(axis=1) * factor
            delta = (values[1] - values[0]).reshape(len(names), len(seeds)).mean(axis=1)
            lo, hi = np.percentile(delta[draw].mean(axis=1) * factor, [2.5, 97.5])
            print(f"{metric:8} {x:8.4f} {y:8.4f} {y-x:+8.4f}  [{lo:+8.4f},{hi:+8.4f}]"
                  f"  {(delta > 0).sum()}/{(delta < 0).sum()}")


if __name__ == "__main__":
    main()
