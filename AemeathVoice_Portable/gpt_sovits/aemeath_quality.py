"""R3 safeguards for Mandarin synthesis. Independent of the model and GPU."""
from itertools import groupby
import logging
import re

import numpy as np
from scipy.signal import sosfilt


def semantic_problem(codes, phone_count, limit=600, *, mandarin=False):
    """Check only the generated codes. The audio prompt must be excluded."""
    n = len(codes)
    if n >= limit:
        return "hit generation limit"
    if not n or n < min(11, phone_count) or n < 1.18 * phone_count - 6:
        return "too few codes"
    # Mandarin training clips have >= 2.07 semantic frames per phone. Allow
    # extra speed and a few boundary frames, but retry a badly truncated clause.
    if mandarin and n < 1.85 * phone_count - 3:
        return "short Mandarin clause"
    # The longest run in the 236 training clips is 11 frames (25 frames/s).
    if any(sum(1 for _ in group) >= 16 for _, group in groupby(codes)):
        return "single-code loop"
    # Distinguish exact acoustic loops from ordinary repeated words.
    for width in range(2, 9):
        run = 0
        for a, b in zip(codes, codes[width:]):
            run = run + 1 if a == b else 0
            if run + width >= 32:
                return "periodic code loop"
    if n > max(82, 5.8 * phone_count + 20):
        return "excess duration"
    return None


class InvalidPrediction(RuntimeError):
    """A draft failed validation. Never return a truncated or looped result."""


def checked_prediction(predict, phone_count, seed, attempts=3, *, mandarin=False):
    """predict(seed, attempt) returns the newly generated codes as a flat list."""
    if attempts < 1:
        raise ValueError("attempts must be positive")
    for attempt in range(attempts):
        current = (seed + 9973 * attempt) % (2 ** 32)
        try:
            codes = predict(current, attempt)
            problem = semantic_problem(codes, phone_count, mandarin=mandarin)
        except InvalidPrediction as exc:
            problem = str(exc) or "invalid sequence"
        if not problem:
            return codes, current
        logging.warning("Rejected TTS draft %d/%d (%s)", attempt + 1, attempts, problem)
    raise InvalidPrediction("多次生成均检测到异常长音或长度异常，请缩短这句话后重试")


def split_mandarin(text, limit=38):
    """Keep short utterances intact. Prefer sentence or clause breaks for long ones."""
    text = text.strip()
    if not text or not any(ch.isalnum() for ch in text):
        raise ValueError("请输入要朗读的文字")
    if limit < 8:
        raise ValueError("limit must be at least 8")
    chunks = []
    strong = re.compile(r'[。！？!?…\n]+[”’」』）]*')
    weak = re.compile(r'[，、；：,;:\s]+[”’」』）]*')
    while len(text) > limit:
        # Leave room for at least one word at the end.
        window = text[:min(limit, len(text) - 3)]
        cut = 0
        for punct in (strong, weak):
            stops = [m.end() for m in punct.finditer(window) if m.end() >= 6]
            if stops:
                cut = stops[-1]
                break
        if not cut:
            cut = len(window)
            # Keep written numbers and Latin words intact where feasible.
            match = re.search(r'[A-Za-z0-9.]+$', window)
            if match and match.start() >= 6 and re.match(r'[A-Za-z0-9.]', text[cut]):
                cut = match.start()
        part, text = text[:cut].strip(), text[cut:].lstrip()
        if part and any(ch.isalnum() for ch in part):
            chunks.append(part)
        elif part and chunks:
            chunks[-1] += part
    if any(ch.isalnum() for ch in text):
        chunks.append(text)
    elif text and chunks:
        chunks[-1] += text
    return chunks


# Two K-weighting biquads at 32 kHz, shelf (+4 dB, 1500 Hz, Q=1/sqrt(2))
# followed by high-pass (38 Hz, Q=0.5). The filtered copy is used only to measure level.
_WEIGHTING = np.array([
    [1.51132131101979, -2.46571344359720, 1.04211713584666, 1., -1.53957287254022, .62729787580947],
    [.99258022954711, -1.98516045909422, .99258022954711, 1., -1.98513283000125, .98518808818719],
])


def level_32k(audio, target=-20.0):
    """Apply one constant gain to a 32 kHz mono utterance, with sample peak headroom."""
    raw = np.asarray(audio, dtype=np.float32)
    if raw.ndim != 1 or not raw.size or not np.isfinite(raw).all():
        raise ValueError("合成音频为空或数值异常")
    peak = float(np.max(np.abs(raw)))
    if peak < 1e-5:
        raise ValueError("合成音频为静音")
    measured = sosfilt(_WEIGHTING, raw)
    if len(measured) < 12800:
        measured = np.pad(measured, (0, 12800 - len(measured)))
    blocks = np.lib.stride_tricks.sliding_window_view(measured, 12800)[::3200]
    energy = np.mean(blocks * blocks, axis=1)
    active = energy[energy > 10 ** ((-70.0 + .691) / 10)]
    db = 0.0
    if active.size:
        gated = active[active >= .1 * active.mean()]
        loudness = -0.691 + 10 * np.log10(gated.mean())
        db = float(np.clip(target - loudness, -6., 6.))
    return raw * np.float32(min(10 ** (db / 20), .89 / peak))


def join_32k(parts):
    """Join independently generated clauses, fading only the adjoining 4 ms."""
    if not parts:
        raise ValueError("没有可以合成的台词")
    if len(parts) == 1:
        return parts[0][1]
    output = []
    for i, (text, wav) in enumerate(parts):
        w = np.array(wav, dtype=np.float32, copy=True)
        fade = np.linspace(0, 1, min(128, len(w) // 2), dtype=np.float32)
        if i:
            w[:len(fade)] *= fade
        if i + 1 < len(parts):
            if len(fade):
                w[-len(fade):] *= fade[::-1]
            gap = 160 if re.search(r'[。！？!?…][”’」』）]*$', text) else 70
            output.extend((w, np.zeros(32 * gap, dtype=np.float32)))
        else:
            output.append(w)
    return np.concatenate(output)
