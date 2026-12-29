"""Phase-independent losses for 32 kHz decoder waveform updates.

Keep low-frequency speech close to the unmodified decoder and use higher
partial statistics from an aligned example. Teacher bandwidth is explicit.
"""

import torch
import torch.nn.functional as F


def _wave(x):
    energy = x.square().mean(-1, keepdim=True)
    return 0.105 * x / torch.sqrt(energy + 1.0e-5)


def _stft(x, fft):
    return torch.stft(
        x,
        fft,
        fft // 4,
        window=torch.hann_window(fft, device=x.device),
        return_complex=True,
        center=False,
    )


def _absolute_error(y, t, beta):
    return F.smooth_l1_loss(y, t, beta=beta)


def spectra(pred, raw, teacher, real=None):
    """Return timbral fit, high-band texture match and two content anchors."""
    args = [pred, raw, teacher]
    if real is not None:
        args.append(real)
    assert all(a.shape == args[0].shape and a.ndim == 2 for a in args)
    xs = _wave(torch.cat(args, 0))
    result = []
    for n in (512, 1024, 2048):
        spec = _stft(xs, n)
        hz = torch.arange(1, n // 2 + 1, device=xs.device) * 32000.0 / n
        mags = spec[:, 1:].abs()
        # Compress bins but retain quiet spectral valleys.
        energy = torch.log1p(15.0 * mags / (n / 1024.0) ** 0.5)
        a, b, c, *real_log = energy.chunk(len(args))
        # Direct content anchor. Larger weight around formants, softer in the upper bands.
        low = torch.where(hz <= 4800, 1.0, torch.where(hz <= 10000, 0.48, 0.22))
        hold = ((a - b).abs() * low[None, :, None]).mean()
        # Prioritize teacher partials in the band covered by the 24kHz vocoder.
        width = torch.clamp((10900.0 - hz) / 1000.0, 0, 1)
        width = width * torch.clamp((hz - 120.0) / 2200.0, 0.1, 1.0)

        def env(y, unit):
            return F.avg_pool2d(y[:, None], (unit, 3), stride=(unit, 1))[:, 0]

        def agreement(y, t, limit, avg):
            p = env(y, avg)
            q = env(t, avg)
            d = F.smooth_l1_loss(p, q, reduction="none", beta=0.18)
            return (d * limit.view(-1, avg).mean(1)[None, :, None]).mean()

        teacher_fit = agreement(a, c, width, n // 256)

        # Temporal/spectral envelope and spectral sparsity per band.
        # Statistics avoid fitting the source's waveform phase or exact pitch.
        def stats(y):
            bands = y.reshape(y.size(0), 32, -1, y.size(-1))
            magn = bands.mean(2)
            bright = bands.amax(2) - magn
            contrast = (bands - magn.unsqueeze(2)).abs().mean(2)
            return torch.stack(
                [
                    magn.mean(-1),
                    bright.mean(-1),
                    contrast.mean(-1) * 2.0,
                    magn.diff(dim=-1).abs().mean(-1) * 2.0,
                ],
                1,
            )

        target = real_log[0] if real is not None else c
        va, vb = stats(a), stats(target)
        mask = 1.0 if real is not None else width.reshape(32, -1).mean(-1)
        colour = (F.smooth_l1_loss(va, vb, beta=0.11, reduction="none") * mask).mean()
        # Conserve the original phase in the speech-dominant bands. The anchor
        # operates on the error's subbands and has zero gradient at equality.
        p, q, *_ = spec[:, 1:].chunk(len(args))
        z = ((p - q).abs() * low[None, :, None]).square().mean(-1)
        phase = (torch.sqrt(z + 1.0e-4) - 0.01).mean() / (n / 1024.0) ** 0.5
        real_fit = (
            agreement(a, target, torch.ones_like(hz), n // 64)
            if real is not None
            else teacher_fit * 0.0
        )
        result.append(torch.stack([teacher_fit, colour, hold, phase, real_fit]))
    return torch.stack(result).mean(0)


def stationary_tones(x, target):
    # Penalize fixed, narrow excesses that persist across an entire segment.
    a = _stft(_wave(torch.cat([x, target], 0)), 1024)[:, 1:].abs()
    z = torch.log1p(130.0 * a)
    mean = z.mean(-1)
    prominence = (
        mean - F.avg_pool1d(mean[:, None], 13, 1, 6, count_include_pad=False)[:, 0]
    )
    p, t = prominence.chunk(2)
    excess = (p[:, 128:] - torch.clamp(t[:, 128:], min=0.15)).clamp_min(0)
    return (excess.square().mean(-1) + 0.04 * excess.amax(-1)).mean()


if __name__ == "__main__":
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    t = torch.arange(32000) / 32000.0
    x = (0.1 * torch.sin(t * 252 * 6.283185) + 0.004 * torch.randn(len(t)))[None]
    y = (x + 0.01 * torch.sin(6.283185 * 14000 * t)).requires_grad_()
    assert max(spectra(x, x, x, x)) < 0.000001
    assert stationary_tones(x, x) < 1.0e-7
    low = spectra(y, x, x)
    loss = spectra(y, x, x, x)
    tones = stationary_tones(y, x)
    print(
        "limited",
        low.detach().tolist(),
        "wide",
        loss.detach().tolist(),
        float(tones.detach()),
    )
    assert (
        tones > 0.002
        and loss[1] > 0.00005
        and low[4] == 0.0
        and loss[4] > 0
        and loss[1] > low[1]
    )
    (loss.sum() + tones).backward()
    assert y.grad.isfinite().all() and y.grad.norm() > 0
    print(
        "losses",
        loss.detach().tolist(),
        float(tones.detach()),
        float(y.grad.norm()),
        flush=True,
    )
