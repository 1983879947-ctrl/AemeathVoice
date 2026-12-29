"""Validate the historical numeral corrections against the actual published results."""
import csv
from functools import lru_cache
from pathlib import Path
import re
import unittest

from mandarin_numbers import normalize_numbers

DOCS = Path(__file__).resolve().parents[1] / "docs"


def read(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def identity(r):
    group = r["label"] if "label" in r else f"{r['model']}_{r['drafts']}"
    return group, r["text_id"], r["seed"], r["sha256"]


@lru_cache(maxsize=32)
def source(name):
    rows = read(DOCS / name)
    found = {identity(row): row for row in rows}
    if len(found) != len(rows):
        raise ValueError(f"Duplicate matching key in {name}")
    return found


def syllables(text):
    from pypinyin import lazy_pinyin
    value = normalize_numbers(text.replace("著", "着"))
    return lazy_pinyin("".join(re.findall("[一-鿿]", value)))


def edits(left, right):
    prev = list(range(len(right) + 1))
    for i, x in enumerate(left, 1):
        row = [i]
        for j, y in enumerate(right, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


class AuditTests(unittest.TestCase):
    def test_audit(self):
        seen = set()
        tracks = set()
        for r in read(DOCS / "asr-numbers.csv"):
            key = (r["source"], identity(r))
            self.assertNotIn(key, seen)
            self.assertNotEqual(r["old"], r["corrected"])
            seen.add(key)
            tracks.add(r["sha256"])
            matched = source(r["source"])[identity(r)]
            self.assertEqual(r["corrected"], matched.get("asr", matched.get("whisp")))
            self.assertEqual(r["normalized"], normalize_numbers(r["transcript"]))
        self.assertEqual(len(seen), 199)
        self.assertEqual(len(tracks), 163)

    def test_phonetic_distance(self):
        try:
            import pypinyin  # noqa: F401
        except ImportError:
            self.skipTest("Install pypinyin to check the phonetic edit distances")
        for r in read(DOCS / "asr-numbers.csv"):
            example = source(r["source"])[identity(r)]
            distance = edits(syllables(example["text"]), syllables(r["transcript"]))
            self.assertEqual(distance, int(r["corrected"]), identity(r))


if __name__ == "__main__":
    unittest.main()
