"""Localized harmonic regularity in 32 kHz speech.

Estimate F0 and the voiced mask from a frozen signal. At the center of a
stationary vowel, measure the spectrum's first cosine moment in pitch units.
This is a bounded periodicity score, with no preference for a waveform phase.
Avoid imposing harmonics on breathing, fricatives, or strong pitch glides.
"""

import torch
import torch.nn.functional as F


def _stft(x):
    # 40 ms at 32 kHz, evaluating every 10 ms, centered by a Hann window.
    w = torch.hann_window(1280, device=x.device)
    z = torch.fft.rfft((x.unfold(1, 1280, 320) * w), n=2048, dim=-1)
    return z.real.square() + z.imag.square()


@torch.no_grad()
def mask_and_period(p):
    w = torch.hann_window(1280, device=p.device)
    wc = torch.fft.irfft(torch.fft.rfft(w, 2048).abs().square(), 2048)[:265]
    ac = torch.fft.irfft(p, n=2048)[..., :265]
    ac = (ac / (ac[..., :1] + 0.00001)) * (wc[0] / wc)
    lag = torch.arange(265, device=p.device, dtype=p.dtype)
    peaks = F.pad(
        (ac[..., 1:-1] > ac[..., :-2]) & (ac[..., 1:-1] >= ac[..., 2:]), (1, 1)
    )
    good = (lag >= 62) & (lag <= 251) & peaks
    ix = (
        (ac - 0.12 * torch.log2(lag / 60.0 + 1))
        .masked_fill(~good, -2.0)
        .argmax(-1, keepdim=True)
    )
    amp = ac.gather(-1, ix)
    left = ac.gather(-1, (ix - 1).clamp_min(0))
    right = ac.gather(-1, ix + 1)
    sub = 0.5 * ((right - left) / (2.0 * amp - left - right).clamp_min(1.0e-5)).clamp(
        -1.0, 1.0
    )
    tau = ix.float() + sub
    high = 10.0 * torch.log10((p.sum(-1, keepdim=True) + 0.0001) / 1024.0)
    conf = (
        ((amp - 0.60) / 0.26).clamp(0, 1)
        * ((high + 10.0) / 9.0).clamp(0, 1)
        * (ix >= 62)
    )
    # require nearby frames to be voiced and within a semitone
    pitch = torch.log2(tau.clamp_min(1)) * 12.0
    pair = torch.minimum(conf[:, 1:], conf[:, :-1])
    pair = pair * ((1.25 - pitch.diff(dim=1).abs()) / 0.95).clamp(0, 1)
    stable = torch.minimum(pair[:, 1:], pair[:, :-1])
    return F.pad(stable, (0, 0, 1, 1)), tau


def moments(p, period):
    hz = torch.arange(p.size(-1), device=p.device) * 32000.0 / 2048.0
    bands = p.new_tensor([[1600, 3400], [3400, 6000], [6000, 10500], [10500, 15000]])

    def edge(z):
        return (z / 160.0 + 0.5).clamp(0.0, 1.0)

    mask = edge(hz[:, None] - bands[:, 0]) * edge(bands[:, 1] - hz[:, None])
    # A broadband floor keeps nearly silent bands from dominating the gradient.
    cos = torch.cos(hz * (6.283185307179586 / 32000.0) * period)
    den = p @ mask
    e0 = p.sum(-1, keepdim=True).detach()
    power = den + e0 * 2.0e-5 + 0.0001
    return (p * cos) @ mask / power, torch.log(power)


def analyze(x):
    p = _stft(x)
    conf, tau = mask_and_period(p)
    mu, energy = moments(p, tau)
    return mu, energy, conf


def regularize(x, raw, offset):
    """Return harmonic deficit, high-band level anchor, before/after diagnostics."""
    p, q = _stft(torch.cat((x, raw.detach()), dim=0)).chunk(2)
    conf, tau = mask_and_period(q)
    a, level = moments(p, tau)
    b, anchor = moments(q, tau)
    strength = b.new_tensor(offset)
    # Sound that is already strongly harmonic should retain its own contrast.
    weight = ((0.45 - b) / 0.33).clamp(0.0, 1.0) * strength.ne(0.0)
    aim = (b + strength * weight).clamp(-0.99, 0.99)
    boost = F.smooth_l1_loss(a, aim, reduction="none", beta=0.065)
    hold = F.smooth_l1_loss(level, anchor, reduction="none", beta=0.4)

    def reduce(values):
        return (conf * values).sum((0, 1)) / conf.sum().clamp_min(18.0)

    loss = reduce(boost).mean()
    level_loss = reduce(hold).mean()
    return torch.cat([loss[None], level_loss[None], reduce(b), reduce(a), reduce(aim)])


if __name__ == "__main__":
    torch.manual_seed(5092)
    torch.set_num_threads(2)
    t = torch.arange(32000) / 32000.0
    x = 0.13 * torch.sin(t * 250.0 * 6.2831853)[None]
    noise = 0.006 * torch.randn_like(x)
    high = 0.015 * torch.sin(t * 8000.0 * 6.2831853)[None]
    a = x + noise
    b = a + high
    base, _, conf = analyze(a)
    boosted, _, _ = analyze(b)
    assert float(conf.mean()) > 0.75 and float((boosted - base)[..., 2].mean()) > 0.4
    assert analyze(torch.zeros_like(a))[-1].sum() == 0
    assert analyze(noise)[-1].sum() == 0
    z = a.clone().requires_grad_()
    opt = regularize(z, a, [0, 0, 0.1, 0.05])
    opt[0].backward()
    assert opt[0] > 0 and z.grad.norm() > 0 and z.grad.isfinite().all()
    assert regularize(a, a, [0] * 4)[:2].abs().max() < 1.0e-7
    print("clean / stronger harmonic", base.mean((0, 1)), boosted.mean((0, 1)))
    print("loss / gradient", float(opt[0].detach()), float(z.grad.norm()), flush=True)
