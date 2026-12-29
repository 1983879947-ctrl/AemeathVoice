"""Inspect the onset of one or more mono 32 kHz speech files at the same loudness.

Flags isolated, low-level aperiodic sounds for listening. This is neither an
ASR error detector nor an audio editor. It does not change the files.
"""

import argparse
import json
from pathlib import Path
import soundfile as sf
import numpy as np
from scipy.ndimage import binary_closing


def detect(x):
    x = np.asarray(x, np.float32)
    if len(x) < 4800:
        return dict(first=None, events=[], lead=0, inside=0)
    z = np.lib.stride_tricks.sliding_window_view(np.pad(x, (640, 640)), 1280)[::320]
    z = z * np.hanning(1280)
    db = 10 * np.log10(np.sum(z * z, axis=1) / 480 + 1.0e-10)
    power = abs(np.fft.rfft(z)) ** 2
    tilt = 10 * np.log10(
        (power[:, 65:].sum(-1) + 1e-9) / (power[:, 5:40].sum(-1) + 1e-9)
    )
    corr = np.fft.irfft(power)
    pulse = corr[:, 60:221].max(1) / (corr[:, 0] + 1e-8)
    high = np.nonzero(db >= -28)[0]
    if not len(high):
        return dict(first=None, events=[], lead=0, inside=0)
    events = []
    # Group active frames at the same absolute level for all normalized audio.
    active = binary_closing(db > -52, structure=np.ones(4, bool))
    edges = np.flatnonzero(np.diff(np.r_[0, active, 0])).reshape(-1, 2)
    for j, (a, b) in enumerate(edges):
        if b - a < 6 or b - a > 45 or j + 1 == len(edges):
            continue
        nxt = edges[j + 1, 0]
        if nxt - b < 7:
            continue
        peak = db[a:b].max()
        if peak > -28 or peak < -48:
            continue
        close = slice(a, b)
        highnoise = (
            (pulse[close] < 0.45) & (tilt[close] > 1.0) & (db[close] > peak - 11.0)
        ).sum()
        if highnoise < 5:
            continue
        before = bool(a < high[0])
        if not before and a - edges[j - 1, 1] < 4:
            continue
        events.append(
            dict(
                start=round(a * 0.01, 3),
                end=round(b * 0.01, 3),
                peak=round(float(peak), 2),
                before=before,
                gap=round((nxt - b) * 0.01, 3),
            )
        )
    return dict(
        first=round(high[0] * 0.01, 3),
        events=events,
        lead=int(any(q["before"] for q in events)),
        inside=sum(not q["before"] for q in events),
    )


def measure(path):
    x, sr = sf.read(path, dtype="float32")
    if sr != 32000 or x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError(f"需要 32 kHz 单声道语音 {Path(path).name}")
    return detect(x)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wav", type=Path, nargs="+")
    for path in p.parse_args().wav:
        print(json.dumps(dict(file=path.name, **measure(path)), ensure_ascii=False))


if __name__ == "__main__":
    main()
