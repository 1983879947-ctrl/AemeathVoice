"""Exploratory analysis of voiced harmonic contrast in 32 kHz dialogue.

Requires numpy, scipy, soundfile, praat-parselmouth. No model weights.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import parselmouth as pm
from scipy import ndimage as ndi, signal as sig


def stats(a, p=50):
    return float(np.percentile(a, p)) if len(a) else None


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-12))


def analyze(x):
    y = sig.resample_poly(x, 1, 2)
    p = pm.Sound(y, 16000).to_pitch_ac(
        time_step=0.005, pitch_floor=110.0, pitch_ceiling=650.0, voicing_threshold=0.49
    )
    times = p.xs()
    fr = p.selected_array["frequency"]
    quality = p.selected_array["strength"]
    midi = 12.0 * np.log2(fr.clip(min=110) / 220.0)
    # Band energies are computed from common 40 ms windows.
    centers = np.round(times * 32000).astype(int)
    z = np.lib.stride_tricks.sliding_window_view(np.pad(x, (640, 640)), 1280)[centers]
    w = np.hanning(1280).astype("float32")
    energy = db(np.sum((z * w) ** 2, axis=1) / np.sum(w**2))
    active = energy > np.percentile(energy, 95) - 23.0
    use = (fr > 120) & (fr < 520) & (quality > 0.59) & active
    use[1:] &= abs(np.diff(midi)) < 1.15
    use[:-1] &= abs(np.diff(midi)) < 1.15
    # Exclude voice starts and offsets, preserving the original time coordinates.
    good = ndi.binary_erosion(use, structure=np.ones(7, bool))
    idx = np.flatnonzero(good)
    if len(idx) < 8:
        return dict(voiced=0)
    stable = np.flatnonzero(np.abs(np.gradient(midi)[idx]) < 0.135)
    if len(stable) < 8:
        stable = np.arange(len(idx))
    res = {"voiced": len(idx), "f0": stats(fr[idx]), "stable": len(stable)}
    hz = np.fft.rfftfreq(2048, 1 / 32000)
    a = np.abs(np.fft.rfft(z[idx] * w, n=2048, axis=1)) ** 2
    order = hz[None] / fr[idx, None]
    distance = abs(order - order.round())
    # Inspect near-harmonic and mid-point bins with a symmetric treatment of energy.
    main = distance <= 0.17
    gap = distance >= 0.33
    bands = [(100, 1500), (1500, 3500), (3500, 6000), (6000, 10500), (10500, 15000)]
    total = a[:, (hz >= 100) & (hz < 10500)].sum(1)
    for i, (low, high) in enumerate(bands):
        keep = (hz >= low) & (hz < high)
        mag = a[:, keep]
        harmonic = main[:, keep]
        middle = gap[:, keep]
        peak = (mag * harmonic).sum(1) / harmonic.sum(1).clip(min=1)
        off = (mag * middle).sum(1) / middle.sum(1).clip(min=1)
        contrast = db(peak + 1.0e-10) - db(off + 1.0e-10)
        wave = db((mag.sum(1) + 1.0e-10) / (total + 1.0e-10))
        res[f"b{i}"] = stats(wave)
        res[f"h{i}"] = stats(contrast[stable])
        res[f"w{i}"] = stats(wave, 90) - stats(wave, 10)
    return res


def measure(path):
    x, sr = sf.read(path, dtype="float32")
    if sr != 32000 or x.ndim != 1 or len(x) < 6400 or not np.isfinite(x).all():
        raise ValueError("需要至少 0.2 秒的有效 32 kHz 单声道音频")
    return analyze(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.file:
        print(
            json.dumps(
                dict(file=path.name, **measure(path)),
                ensure_ascii=False,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
