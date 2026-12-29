"""Check the fixed 72-line test plan and the coverage of any scored result table."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

PLAN = Path(__file__).resolve().parents[1] / "docs/holdout72.json"
DIGEST = "27870334c982997e16521bf522dac93ec1fd1d9df40bd0552ea96ad13b8ad929"


def read_plan():
    raw = PLAN.read_text(encoding="utf-8")
    if hashlib.sha256(raw.encode("utf-8")).hexdigest() != DIGEST:
        raise ValueError("The test captions, seeds or plan file have changed")
    plan = json.loads(raw)
    captions = plan["texts"]
    seeds = plan["seeds"]
    normalized = {re.sub(r"[^\u4e00-\u9fff0-9A-Za-z]", "", text) for text in captions.values()}
    if len(captions) != 72 or len(normalized) != 72 or seeds != [83, 607, 9421]:
        raise ValueError("The plan must have 72 distinct lines and three prescribed seeds")
    return {(name, seed): text for name, text in captions.items() for seed in seeds}


def check(rows, expected):
    seen = defaultdict(set)
    for row in rows:
        label = row["label"]
        key = row["text_id"], int(row["seed"])
        if not label or expected.get(key) != row["text"]:
            raise ValueError(f"Unknown or modified example in {label}, {key}")
        if key in seen[label]:
            raise ValueError(f"Repeated example in {label}, {key}")
        if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError(f"Invalid WAV digest in {label}, {key}")
        seen[label].add(key)
    if len(seen) < 2:
        raise ValueError("Expected a comparison of at least two systems")
    for label, keys in seen.items():
        if keys != set(expected):
            raise ValueError(f"{label} is missing {len(set(expected) - keys)} examples")
    return list(seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path)
    parser.add_argument("--r31", action="store_true", help="Require all five R3.1 conditions")
    args = parser.parse_args()
    if args.r31 and not args.results:
        parser.error("--r31 needs a results CSV")
    grid = read_plan()
    print("OK 72 lines x 3 seeds =", len(grid), "per system")
    if args.results:
        with args.results.open(encoding="utf-8-sig", newline="") as stream:
            systems = check(csv.DictReader(stream), grid)
        if args.r31 and set(systems) != {"r3", "r3strong", "mx3", "mx3off", "c2"}:
            raise ValueError(f"Unexpected R3.1 systems {sorted(systems)}")
        print("OK complete paired coverage for", ", ".join(systems))
