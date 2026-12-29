"""Build an entirely offline listening page, or refresh peak envelopes for the repository.

Run without arguments to package the audio with the HTML in the ignored
aemeath_outputs directory. Needs Python 3.11, no external packages.
"""
import argparse
from array import array
import base64
import hashlib
import json
from pathlib import Path
import sys
import wave


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "examples"
DATA = ROOT / "listen-data.js"
PREFIX = "window.AEMEATH_LISTEN = "
BARS = 88


def envelope(samples):
    bins = []
    for i in range(BARS):
        block = samples[len(samples) * i // BARS:len(samples) * (i + 1) // BARS]
        bins.append(max(map(abs, block)))
    high = max(bins)
    if high < 200:
        raise ValueError("Missing speech in preview")
    return [round(100 * (v / high) ** .68) for v in bins]


def inspect(index, channel):
    name = channel["file"]
    path = ROOT / name
    if path.name != name or path.suffix != ".wav":
        raise ValueError("Expected a WAV from examples")
    with wave.open(str(path), "rb") as f:
        if f.getparams()[:3] != (1, 2, 32000):
            raise ValueError("Expected mono PCM16 speech at 32 kHz")
        audio = array("h", f.readframes(f.getnframes()))
        if sys.byteorder != "little":
            audio.byteswap()
    channel["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    options = channel["versions"]
    if not (2 <= len(options) <= 4) or len(set(options)) != len(options):
        raise ValueError("Need two to four distinct versions")
    offset = 0
    for row in channel["rows"]:
        if len(row["starts"]) != len(options):
            raise ValueError("Each version needs a start time")
        for value in row["starts"]:
            if not isinstance(value, (int, float)):
                raise ValueError("Expected numeric times")
        row["peaks"] = []
        row["durations"] = []
    ordered = [(row, t) for row in channel["rows"] for t in row["starts"]]
    for idx, (row, second) in enumerate(ordered):
        begin = round(second * 32000)
        if begin != offset:
            raise ValueError(f"Inconsistent start time in {name}")
        last = idx == len(ordered) - 1
        following = len(audio) if last else round(ordered[idx + 1][1] * 32000)
        new_row = not last and ordered[idx + 1][0] is not row
        interval = 0 if last else round(32000 * (.84 if new_row else .43))
        end = following - interval
        if end > len(audio) or end - begin < 6400 or any(audio[end:following]):
            raise ValueError(f"Bad pause at {second} s in {name}")
        row["durations"].append(round((end - begin) / 32000, 5))
        row["peaks"].append(envelope(audio[begin:end]))
        offset = following
    print(index + 1, name, len(ordered), "clips")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refresh", action="store_true", help="Update peaks, durations and example checksums")
    p.add_argument("--check", action="store_true", help="Only check WAVs and metadata")
    p.add_argument("--output", type=Path, default=PROJECT / "aemeath_outputs/listen.html")
    args = p.parse_args()
    content = DATA.read_text("utf-8")
    if not content.startswith(PREFIX):
        raise ValueError("Missing listening index")
    table = json.loads(content[len(PREFIX):].strip().removesuffix(";"))
    if len({row["file"] for row in table}) != len(table):
        raise ValueError("Duplicate listening set")
    original = json.dumps(table, sort_keys=True)
    files = [inspect(i, row) for i, row in enumerate(table)]
    if not args.refresh and original != json.dumps(table, sort_keys=True):
        raise ValueError("An example or its timing changed. Check the edit before using --refresh.")
    data = PREFIX + json.dumps(table, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c") + ";\n"
    if args.refresh:
        DATA.write_text(data, encoding="utf8", newline="\n")
    if args.check:
        return
    template = ROOT / "listen.html"
    output = args.output.resolve()
    if output.suffix.lower() != ".html" or output == template.resolve():
        raise ValueError("Choose a separate HTML file")
    tag = '<script src="listen-data.js"></script>'
    html = template.read_text("utf-8")
    if html.count(tag) != 1:
        raise ValueError("Missing metadata tag")
    media = {q.name: base64.b64encode(q.read_bytes()).decode("ascii") for q in files}
    embedded = "<script>" + data + "window.LOCAL_WAV = " + json.dumps(media) + ";</script>"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html.replace(tag, embedded), encoding="utf-8", newline="\n")
    print("Created", output.name, output.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
