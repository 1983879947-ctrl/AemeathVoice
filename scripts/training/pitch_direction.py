"""Small pitch-control experiment for a fixed 50 Hz decoder input and 32 kHz waveform.

The network never sees a held-out recording. Each training target is a requested
semitone change, measured relative to the same latent without the correction.
"""
import torch
from torch import nn
from torch.nn import functional as F

from period_loss import cycle_ac


class Inflection(nn.Module):
    """A zero-semitone request preserves the original decoder input."""

    def __init__(self, channels=192, hidden=96):
        super().__init__()
        self.register_buffer("center", torch.zeros(1, channels, 1))
        self.register_buffer("scale", torch.ones(1, channels, 1))
        self.global_axis = nn.Parameter(torch.zeros(1, channels, 1))
        self.hidden = hidden
        if hidden > 0:
            self.adapter = nn.Sequential(
                nn.Conv1d(channels, hidden, 1),
                nn.SiLU(),
                nn.Conv1d(hidden, hidden, 3, padding=1),
                nn.SiLU(),
                nn.Conv1d(hidden, channels, 1),
            )
            nn.init.zeros_(self.adapter[-1].weight)
            nn.init.zeros_(self.adapter[-1].bias)

    def forward(self, z, steps):
        # Fit center and scale on the training split only. Floor the scale at .025.
        if self.hidden:
            features = ((z - self.center) / self.scale).clamp(-4., 4.)
            delta = self.global_axis + self.adapter(features)
        else:
            delta = self.global_axis
        unit = .33 * torch.tanh(delta / .33)
        return z + steps.clamp(-2.3, 2.3) * unit * self.scale


def local_pitch(wave, base, desired):
    """Return four pitch losses and four detached diagnostics.

    Audio is (batch, samples), controls are (batch, 1, frames). Use a fixed
    reference and a shared crop with exactly 640 audio samples per latent frame.
    """
    if wave.ndim != 2 or wave.shape != base.shape or wave.size(1) < 3 * 640:
        raise ValueError("Expected two aligned 32 kHz batches of at least 60 ms")
    if (desired.ndim != 3 or desired.shape[:2] != (wave.size(0), 1)
            or desired.size(2) * 640 != wave.size(1)):
        raise ValueError("Expected one semitone target per 20 ms frame")

    x = torch.cat([wave, base.detach()])
    rms = (x.square().mean(-1, keepdim=True).detach() + .00005).sqrt()
    ac, ref = cycle_ac(.12 * x / rms).chunk(2)
    lag = torch.arange(81, dtype=ac.dtype, device=ac.device)
    with torch.no_grad():
        local = F.pad((ref[..., 1:-1] > ref[..., :-2]) & (ref[..., 1:-1] >= ref[..., 2:]), (1, 1))
        keep = local & (lag >= 14) & (lag <= 68)
        score = (ref - .08 * torch.log2(1 + lag / 14)).masked_fill(~keep, -1.)
        index = score.argmax(-1, keepdim=True)
        conf = ((ref.gather(-1, index) - .54) / .30).clamp(0, 1) * (index >= 14)
        region = (lag - index).abs() <= torch.maximum(index * .235, lag.new_tensor(3.))
        # 44 ms analysis windows every 5 ms. Interpolate at each window center.
        pos = (torch.arange(ref.size(1), device=ref.device) * 160. + 705.) / 640. - .5
        low = pos.floor().long()
        part = pos - low
        target = ((1. - part) * desired[:, 0, low] + part * desired[:, 0, low + 1]).unsqueeze(-1)

    def period(q):
        prob = (q * 32.).masked_fill(~region, -1.e4).softmax(-1)
        pos = (prob * lag).sum(-1, keepdim=True).clamp_min(1.)
        return torch.log2(pos) * 12., (prob * q).sum(-1, keepdim=True)

    def robust(value, scale):
        return F.smooth_l1_loss(value, torch.zeros_like(value), beta=scale, reduction="none")

    def avg(weight, value):
        return (weight * value).sum() / weight.sum().clamp_min(1.)

    changed, quality = period(ac)
    original, level = period(ref)
    actual = original - changed
    distance = actual - target
    with torch.no_grad():
        adjacent = torch.minimum(conf[:, 1:], conf[:, :-1]) * (original.diff(dim=1).abs() < 1.05)
        triples = torch.minimum(adjacent[:, 1:], adjacent[:, :-1])

    pitch = avg(conf, robust(distance, .4))
    motion = avg(adjacent, robust(distance.diff(dim=1), .22))
    extra = avg(triples, F.relu(actual.diff(n=2, dim=1).abs() - .09))
    retain = avg(conf, F.relu(level - quality - .024))
    with torch.no_grad():
        slope = (conf * actual * target).sum() / (conf * target.square()).sum().clamp_min(1.e-6)
        stats = torch.stack([slope, avg(conf, distance.abs()), avg(conf, target.abs()), avg(conf, actual.abs())])
    return torch.stack([pitch, motion, extra, retain]), stats


def colour(wave, base, filters):
    """Compare coarse spectral energy and short-term level at matching times."""
    x = torch.cat([wave, base.detach()])
    x = x / (base.square().mean(-1, keepdim=True).repeat(2, 1).sqrt().detach() + 1.e-4)
    stft = torch.stft(x, n_fft=1024, hop_length=320, win_length=960,
                      window=torch.hann_window(960, device=x.device), center=False, return_complex=True)
    energy = filters @ stft.abs().square()
    pred, ref = (.5 * torch.log(1. + energy)).chunk(2)
    with torch.no_grad():
        weight = (ref.mean(1, keepdim=True) / 2.2).clamp(.12, 1.)
    change = pred - ref
    smooth = F.avg_pool1d(change, 4, 1).abs().mean()
    mean = (weight * change).mean(-1).abs().mean()
    fine = (change.abs() * weight).mean()
    amp = .5 * torch.log(F.avg_pool1d(x.square().unsqueeze(1), 960, 320) + .0001)
    loudness = (amp[:len(wave)] - amp[len(wave):]).abs().mean()
    return torch.stack([mean, fine, smooth, loudness])
