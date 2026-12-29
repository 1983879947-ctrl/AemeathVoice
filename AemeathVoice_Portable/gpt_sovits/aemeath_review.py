"""Offline comparison of several drafts. No reference to a validation recording at run time."""
import functools
import json
import os
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.fft import rfft, irfft
from scipy.ndimage import maximum_filter1d, median_filter

from aemeath_readback import Readback
from aemeath_quality import InvalidPrediction


def unit(x):
    return x / max(np.linalg.norm(x), 1e-8)


def center(path):
    stats = json.loads(Path(path).read_text("utf-8"))
    if stats["version"] != 1:
        raise ValueError("音色度量配置版本错误")
    a = np.array(stats["centroids"], dtype=np.float32)
    if a.shape != (2, 192) or not np.isfinite(a).all():
        raise ValueError("音色度量配置错误")
    return a


class Speaker:
    def __init__(self, path, threads=2):
        import onnxruntime as ort

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        opt.inter_op_num_threads = 1
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(str(path), sess_options=opt, providers=["CPUExecutionProvider"])

    def embedding(self, x):
        import torch
        from torchaudio.compliance.kaldi import fbank

        fb = fbank(
            torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None],
            num_mel_bins=80, sample_frequency=16000, dither=0., snip_edges=True
        ).numpy()
        fb -= fb.mean(0, keepdims=True)
        return unit(self.net.run(None, {"x": fb[None]})[0][0])


def _percentile(x, q, default):
    return float(np.percentile(x, q)) if len(x) else default


def periodicity(x):
    """Local, octave-tolerant pulse estimates for ranking, not clinical jitter."""
    x = np.asarray(x, dtype=np.float32)
    length = 640
    if len(x) < 2 * length:
        return 0., 0., 0., 0., 0., 0.
    frames = np.lib.stride_tricks.sliding_window_view(x, length)[::160]
    frames = frames - frames.mean(-1, keepdims=True)
    energy = (frames * frames).mean(1)
    loud = energy > max(1e-8, np.percentile(energy, 95) * .004)
    window = np.hanning(length).astype(np.float32)
    z = frames * window
    corr = irfft(np.abs(rfft(z, 2 * length)) ** 2)[:, :150]
    normal = irfft(np.abs(rfft(window, 2 * length)) ** 2)[:150]
    corr = corr / (corr[:, :1] + 1e-8) * (normal[0] / normal)
    lags = np.arange(26, 146)
    a = corr[:, lags]
    candidates = np.where(
        a == maximum_filter1d(corr, size=3, axis=-1)[:, lags],
        a - .055 * np.log2(lags / 26), -1.
    )
    k = np.arange(len(a))
    peak = lags[candidates.argmax(-1)]
    strength = corr[k, peak]
    best = candidates.max(-1)
    use = (best > .47) & loud
    left, right = corr[k, peak - 1], corr[k, peak + 1]
    offset = np.clip(.5 * (right - left) / np.maximum(1e-8, 2 * strength - left - right), -.5, .5)
    f = 16000 / (peak + offset)
    tone = 12 * np.log2(f / 240)
    indices = np.flatnonzero(use)
    gaps = np.split(indices, np.nonzero(np.diff(indices) > 1)[0] + 1)
    changes = []
    jitter = []
    for ix in gaps:
        if len(ix) >= 13:
            # Only isolated octave jumps are replaced in the measurement.
            t = tone[ix]
            m = median_filter(t, size=3, mode="nearest")
            t = np.where(abs(t - m) > 8., m, t)
            changes.extend(abs(t[2:-2] - signal.savgol_filter(t, 11, 2)[2:-2]))
            jitter.extend(abs(np.diff(t, n=2)))
    return (
        _percentile(changes, 95, .7), _percentile(jitter, 85, .42),
        _percentile(f[use], 50, 250.), _percentile(strength[use], 50, .7),
        _percentile(tone[use], 90, 6.) - _percentile(tone[use], 10, -5.),
        float(np.mean(use)),
    )


def sound_features(x, speaker, centroids):
    v = speaker.embedding(x)
    a, b = centroids @ v
    shake, cycle, hz, clarity, span, voiced = periodicity(x)
    return dict(story_fit=float(a), studio_fit=float(b), shake=shake, cycle=cycle,
                pitch=hz, clarity=clarity, span=span, voiced=voiced)


def rank(r):
    # Text mismatches matter most. Limit the value of ASR confidence, particularly
    # for short particles. Do not reward a completely flat or abnormally slow voice.
    edits = 1.05 * r["edits"] + .4 * r["delete"] + .15 * r["insert"]
    accuracy = -edits + .40 * np.clip(r["conf"], -1.0, 0.) + .14 * np.clip(r["conf10"], -1.6, 0.)
    identity = 4.2 * (r["story_fit"] - .78) + 3.6 * (r["studio_fit"] - .74)
    calm = -.57 * np.clip(r["shake"] - .58, -.2, 1.4) - .25 * np.clip(r["cycle"] - .42, -.18, 1.1)
    if r["len"] >= 5:
        calm -= 1.00 * np.clip(r["shake"] - .58, -.24, .65)
        calm -= .63 * np.clip(r["cycle"] - .42, -.16, .52)
    clarity = 3.2 * np.clip(r["clarity"] - .92, -.15, .05)
    syll = r["len"]
    comfort = -.003 * max(0., abs(r["pitch"] - 260) - 27.)
    if syll > 7:
        comfort -= .055 * (max(0., 6.4 - r["span"]) + max(0., r["span"] - 16.))
        comfort -= .07 * max(0., abs(syll / r["dur"] - 4.25) - 1.25)
    return float(accuracy + identity + calm + clarity + comfort)


class Examiner:
    def __init__(self, folder):
        self.asr = Readback(folder)
        self.speaker = Speaker(folder / "camp.onnx")
        self.centroids = center(Path(__file__).with_name("aemeath_centroids.json"))

    def measure(self, text, wave, rate=32000):
        x = signal.resample_poly(wave, 16000, rate).astype(np.float32)
        info = self.asr.evaluate(text, x, 16000)
        info["dur"] = len(wave) / rate
        info.update(sound_features(x, self.speaker, self.centroids))
        info["quality"] = rank(info)
        return info


def directory():
    default = Path(__file__).resolve().parents[1] / "models" / "review"
    return Path(os.environ.get("AEMEATH_REVIEW_DIR") or default)


def available():
    base = directory()
    sizes = {"model.int8.onnx": 239233841, "tokens.txt": 315894, "camp.onnx": 28281139}
    return all((base / k).is_file() and (base / k).stat().st_size == v for k, v in sizes.items())


@functools.lru_cache(maxsize=1)
def reviewer():
    if not available():
        raise ValueError("多次择优需要本地校对模型，请先运行 scripts/setup_review.py 或改用单次合成")
    return Examiner(directory())


def choose(text, generate, count, examine, audit=None):
    """Select one unmodified complete draft per clause, with a finite retry budget."""
    if not 2 <= count <= 4:
        raise ValueError("择优次数应为 2 至 4")
    best = None
    for number in range(count):
        try:
            wave, seed = generate(number)
        except InvalidPrediction:
            continue
        stats = examine(text, wave)
        score = stats["quality"]
        if np.isfinite(score) and (best is None or score > best[0]):
            best = (score, wave, seed, stats["edits"], number)
    if best is None:
        raise InvalidPrediction("所有候选均未通过检查，请缩短这一句后重试")
    if audit is not None:
        audit.append(dict(seed=int(best[2]), edits=int(best[3]), draft=best[4] + 1))
    return best[1]
