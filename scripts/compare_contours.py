"""Compare the F0 tracks of two recordings of one line. Inputs remain local."""
import argparse
import json
from pathlib import Path

import numpy as np
import parselmouth as pm
from scipy import ndimage, signal
import soundfile as sf


def contour(wave, rate):
    if wave.ndim == 2:
        wave = wave.mean(-1)
    if wave.ndim != 1 or len(wave) < .14 * rate or not np.isfinite(wave).all():
        raise ValueError("Audio is too short, non-finite or has an invalid shape")
    samples = signal.resample_poly(wave, 16000, rate)
    track = pm.Sound(samples, 16000).to_pitch_ac(
        time_step=.005, pitch_floor=110, pitch_ceiling=650, voicing_threshold=.49
    )
    f = track.selected_array["frequency"]
    voiced = f[f > 0]
    if len(voiced) < 25:
        raise ValueError("Not enough voiced frames for a reliable measurement")
    pitch = ndimage.median_filter(12 * np.log2(voiced / 220), size=5)
    tail = pitch[-65:]
    center = np.median(pitch)
    last = np.median(tail[-10:])
    values = {
        "median": center,
        "span": np.percentile(pitch, 90) - np.percentile(pitch, 10),
        "end": last - center,
        "rise": last - np.median(tail[:16])
    }
    return values, np.interp(np.linspace(0, len(pitch) - 1, 40), np.arange(len(pitch)), pitch)


def compare(reference, generated):
    original, a = contour(*reference)
    synthesis, b = contour(*generated)
    result = {}
    for key in original:
        difference = float(synthesis[key] - original[key])
        result[key + "_diff"] = difference
        if key in ("end", "rise"):
            result[key + "_err"] = abs(difference)
    for name, region in [("line", slice(None)), ("tail", slice(-8, None))]:
        x, y = a[region], b[region]
        result[name + "_mae"] = float(np.mean(np.abs(x - y)))
        x, y = x - x.mean(), y - y.mean()
        result[name + "_corr"] = float((x @ y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1.e-6))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference", type=Path)
    ap.add_argument("generated", type=Path)
    opts = ap.parse_args()
    pair = [sf.read(path, dtype="float32") for path in (opts.reference, opts.generated)]
    print(json.dumps(compare(*pair), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
