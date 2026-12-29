"""Bounded time correction on reliable voiced intervals. Keeps pauses and duration."""
import numpy as np
from scipy import ndimage as ndi, signal
from scipy.fft import irfft, rfft
from scipy.interpolate import CubicSpline


def pitch_track(x):
    # Keep low harmonics. A 36 ms window moves in 5 ms steps.
    z = signal.resample_poly(x, 1, 4).astype(np.float32, copy=False)
    width, step = 288, 40
    frames = np.lib.stride_tricks.sliding_window_view(z, width)[::step]
    f = frames - frames.mean(-1, keepdims=True)
    power = (f * f).mean(1)
    win = np.hanning(width).astype(np.float32)
    ac = irfft(abs(rfft(f * win, 2 * width)) ** 2)[:, :78]
    wc = irfft(abs(rfft(win, 2 * width)) ** 2)[:78]
    ac *= wc[0] / wc
    ac /= ac[:, :1] + 1.e-7
    cand = np.arange(13, 72)
    sel = ac[:, cand]
    local = (sel >= ac[:, cand - 1]) & (sel > ac[:, cand + 1])
    merit = np.where(local, sel - .08 * np.log2(cand / 13.), -1.)
    i = np.arange(len(ac))
    j = cand[merit.argmax(1)]
    left, right = ac[i, j - 1], ac[i, j + 1]
    peak = ac[i, j]
    offset = .5 * (right - left) / np.maximum(2. * peak - left - right, 1.e-6)
    hz = 8000 / (j + offset.clip(-.5, .5))
    quality = (peak * (merit.max(1) > .42)
               * (power > max(1.e-8, np.percentile(power, 94) * .0025)))
    return 4 * (i * step + width // 2), 12 * np.log2(hz / 240.), quality


def correction(x, amount=.7, limit=.48, width=18., span=1.):
    shift = np.zeros(len(x), np.float64)
    if len(x) < 6400 or amount <= 0 or not np.any(x):
        return shift
    t, pitch, q = pitch_track(x)
    valid = np.flatnonzero(q >= .58)
    if len(valid) < 14:
        return shift
    # Never cross silence, uncertain pitch or abrupt changes of register.
    cuts = (np.diff(valid) > 1) | (np.abs(np.diff(pitch[valid])) > 2.0)
    for region in np.split(valid, np.flatnonzero(cuts) + 1):
        if len(region) < 15:
            continue
        p = pitch[region]
        confidence = ((q[region] - .53) / .27).clip(0, 1)
        r = np.arange(len(p))
        k = np.minimum(r, r[::-1])
        fade = (.5 - .5 * np.cos(np.pi * np.minimum(k / 4., 1.))) * confidence
        # Remove linear variation first so an ordinary tonal glide stays intact.
        base = np.linspace(p[0], p[-1], len(p))
        p = p - base
        delta = ndi.gaussian_filter1d(p, width / 5., mode="reflect") - p
        delta = ndi.gaussian_filter1d(delta, .65)
        delta = limit * np.tanh(amount * delta / limit)
        v = np.expm1(delta * (np.log(2.) / 12.))
        v = fade * (v - (v @ fade) / max(1.e-8, fade.sum()))
        d = np.r_[0., np.cumsum(80. * (v[1:] + v[:-1]))]
        d[-1] = 0.
        # Smooth bound on displacement in samples. The clock always moves forward.
        cap = 32. * span
        d = cap * np.tanh(d / cap)
        if np.max(abs(d)) < .1:
            continue
        knots = t[region]
        sl = slice(knots[0], knots[-1] + 1)
        shift[sl] = CubicSpline(knots, d, bc_type='clamped')(np.arange(sl.start, sl.stop))
    return shift


def stabilize(x, **kwargs):
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 1 or not np.isfinite(a).all():
        raise ValueError("Expected finite mono samples at 32 kHz")
    shift = correction(a, **kwargs)
    peak = np.max(abs(np.diff(shift)), initial=0.)
    if not np.isfinite(peak):
        raise ArithmeticError("Invalid interpolation clock")
    if peak > .075:
        shift *= .075 / peak
    indices = np.flatnonzero(abs(shift) > 1e-6)
    if len(indices) == 0:
        return a.copy()
    dense = signal.resample_poly(a, 8, 1, window=('kaiser', 9.))
    pos = 8. * (indices + shift[indices])
    left = np.floor(pos).astype(int)
    t = pos - left
    out = a.copy()
    out[indices] = dense[left] + (dense[left + 1] - dense[left]) * t
    return out


PRESETS = {
    "light": dict(amount=.7, width=18., limit=.48),
    "balanced": dict(amount=.95, width=24., limit=.65),
    "strong": dict(amount=1.45, width=35., limit=.90, span=1.5),
}


def apply_stability(samples, preset):
    """Process the chosen clause at 32 kHz before loudness matching."""
    if preset == "off":
        return samples
    if preset not in PRESETS:
        raise ValueError("音高稳定选项无效")
    return stabilize(samples, **PRESETS[preset])
