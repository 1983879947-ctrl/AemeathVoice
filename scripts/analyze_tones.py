"""Measure local spectral prominence in 32 kHz speech and summarize the R3 pairs."""
import argparse
import csv
import hashlib
from pathlib import Path
from statistics import median

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import stft

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["label", "text_id", "seed", "sha256"]
FREQUENCIES = (13500, 14000)


def measure(path):
    wave, rate = sf.read(path, dtype="float64")
    if rate != 32000 or wave.ndim != 1 or len(wave) < 2048 or not np.isfinite(wave).all():
        raise ValueError(f"需要至少 64 毫秒、32 kHz 的单声道 WAV 文件 {path}")
    if np.max(abs(wave)) < 1e-5:
        raise ValueError(f"音频为静音 {path}")
    freq, _, spec = stft(wave, rate, nperseg=2048, noverlap=1728, boundary=None, padded=False)
    power = np.abs(spec) ** 2
    level = 10 * np.log10(np.maximum(power.sum(0), 1e-17))
    active = power[:, level > np.quantile(level, .94) - 22]
    relative = active / (active.sum(0, keepdims=True) + 1e-15)
    shape = np.median(10 * np.log10(np.maximum(relative, 1e-17)), axis=1)
    contrast = shape - median_filter(shape, size=15)
    high = (freq >= 7900) & (freq < 15000)
    result = {"peak_hz": float(freq[high][np.argmax(contrast[high])])}
    for hz in FREQUENCIES:
        idx = np.flatnonzero(freq == hz)[0]
        result[f"db_{hz}"] = round(float(contrast[idx]), 4)
    return result


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def recompute(directory, pairs):
    rows = []
    for row in pairs:
        wav = directory / row["label"] / f"{row['seed']}_{row['text_id']}.wav"
        if hashlib.sha256(wav.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"评测原始文件校验失败 {wav}")
        rows.append({**{k: row[k] for k in KEYS}, **measure(wav)})
    return rows


def summarize(rows):
    print("group  N   median_13.5k_dB  median_14k_dB   14k>5dB  highest_at_14k")
    for label in dict.fromkeys(r["label"] for r in rows):
        group = [r for r in rows if r["label"] == label]
        a = [float(r["db_13500"]) for r in group]
        b = [float(r["db_14000"]) for r in group]
        maximum = sum(float(r["peak_hz"]) == 14000 for r in group)
        print(label, len(group), f"{median(a):.2f}", f"{median(b):.2f}", sum(d > 5 for d in b), maximum)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("audio", type=Path, nargs="*", help="32 kHz mono WAVs to measure")
    ap.add_argument("--pairs", type=Path, help="Original paired files in LABEL/SEED_TEXTID.wav")
    ap.add_argument("--out", type=Path, help="Write the recomputed measurements")
    args = ap.parse_args()
    if args.out and not args.pairs:
        ap.error("--out requires --pairs")
    if args.audio:
        if args.pairs:
            ap.error("Do not combine --pairs and individual files")
        for path in args.audio:
            print(path, measure(path))
        return
    pairs = read_csv(ROOT / "docs/r3-paired.csv")
    if args.pairs:
        rows = recompute(args.pairs, pairs)
        if args.out:
            with args.out.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    else:
        rows = read_csv(ROOT / "docs/r3-tones.csv")
    if len(rows) != 180 or any(a[k] != b[k] for a, b in zip(rows, pairs, strict=True) for k in KEYS):
        raise ValueError("频谱表和配对测试的台词、种子或 WAV 文件校验值不匹配")
    summarize(rows)


if __name__ == "__main__":
    main()
