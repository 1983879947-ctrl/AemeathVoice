"""Compare the inference branch with real speech without requiring waveform phase alignment."""
import functools
import torch
import torchaudio
from torch.nn import functional as F


@functools.lru_cache(maxsize=16)
def windows(n, device):
    return torch.hann_window(n, device=device)


@functools.lru_cache(maxsize=12)
def mels(n, count, device):
    return torchaudio.functional.melscale_fbanks(
        n // 2 + 1, 40, 15500, count, 32000, norm="slaney", mel_scale="slaney"
    ).to(device)


def mag(x, n):
    return torch.stft(
        x, n, hop_length=n // 4, window=windows(n, x.device),
        center=False, return_complex=True
    ).abs().transpose(1, 2)


def unit_rms(x):
    return x * (1e-5 + x.square().mean(-1, keepdim=True)).rsqrt() * .10


def correlogram(x):
    # Keep the lower harmonics and compare local periodicity at 10 ms intervals.
    # Approx. 100–666 Hz in the 8 kHz branch. Suppress the impact of unvoiced frames.
    s = F.avg_pool1d(x.unsqueeze(1), 8, stride=4).squeeze(1)
    frames = s.unfold(1, 384, 80)
    frames = (frames - frames.mean(-1, keepdim=True)) * windows(384, x.device)
    ac = torch.fft.irfft(torch.fft.rfft(frames, 768).abs().square(), 768)
    ac = ac[..., 12:81] / (ac[..., :1] + .004)
    return ac


def losses(hat, ref):
    assert hat.ndim == 2 and hat.shape == ref.shape and ref.shape[1] >= 4096
    # Average log energy is measured before RMS normalisation.
    def rms(x):
        return (F.avg_pool1d(x.square().unsqueeze(1), 1280, 320) + 1.e-5).log() * .5

    lvl = F.smooth_l1_loss(rms(hat), rms(ref), beta=.18)
    n = hat.size(0)
    both = unit_rms(torch.cat([hat, ref], dim=0))
    spec = 0.
    detail = 0.
    for fft, count in ((512, 56), (1024, 88), (2048, 128)):
        a = mag(both, fft)
        band = torch.matmul(a, mels(fft, count, hat.device))
        logged = (band + 5.e-5).log()
        spec = spec + (logged[:n] - logged[n:]).abs().mean() / 3
        # Compare partials without taking the logarithm of silence.
        compressed = (a + 1.e-4).pow(.35)
        detail = detail + (compressed[:n] - compressed[n:]).abs().mean() / 3
    ac = correlogram(both)
    z, t = ac[:n], ac[n:]
    weight = (t.amax(-1, keepdim=True) * 2 - .3).clamp(.1, 1.)
    periodicity = ((z - t).abs() * weight).mean()
    change = ((z.diff(dim=1) - t.diff(dim=1)).abs() * weight[:, 1:]).mean()
    return torch.stack([spec, detail, periodicity, change, lvl])


if __name__ == '__main__':
    torch.manual_seed(17)
    torch.set_num_threads(2)
    t = torch.arange(20480) / 32000
    a = (.2 * torch.sin(2 * torch.pi * 245 * t)).repeat(2, 1)
    b = (.2 * torch.sin(2 * torch.pi * 258 * t)).repeat(2, 1).requires_grad_()
    a0 = losses(a, a)
    v = losses(b, a)
    v.sum().backward()
    assert a0.max() < .00001, a0
    assert v[2] > .02 and torch.isfinite(b.grad).all() and b.grad.norm() > 0
    print("Loss check", v.detach().tolist(), float(b.grad.norm()))
