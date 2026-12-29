"""Differentiable local cycle regularization for aligned 32 kHz speech.

Only confident reference periods are supervised. A waveform may have the correct
pitch at a different phase. Compare the periodic pattern of short windows and
allow for reference pitch movement, rather than matching sample-wise phase.
"""
import torch
import torch.nn.functional as F


def cycle_ac(x):
    x = F.avg_pool1d(x.unsqueeze(1), 8, stride=4).squeeze(1)
    f = x.unfold(1, 352, 40)  # 8 kHz, 44 ms with 5 ms steps
    w = torch.hann_window(352, device=f.device).sqrt()
    f = (f - f.mean(dim=-1, keepdim=True)) * w
    s = torch.fft.rfft(f, n=704)
    ac = torch.fft.irfft(s.real.square() + s.imag.square(), n=704)[..., :81]
    wc = torch.fft.irfft(torch.fft.rfft(w, n=704).abs().square(), n=704)[:81]
    return ac / (ac[..., :1] + .002) * (wc[0] / wc)


def cycles(hat, target):
    assert hat.ndim == 2 and target.shape == hat.shape
    mix = torch.cat([hat, target], dim=0)
    power = mix.square().mean(-1, keepdim=True).detach()
    y, x = cycle_ac(.10 * mix / (1e-5 + power).sqrt()).chunk(2)
    # Score true local maxima. A small bias towards the earliest credible peak
    # helps prevent a switch to integer multiples of the voice period.
    lag = torch.arange(81, dtype=x.dtype, device=x.device)
    with torch.no_grad():
        keep = (x[..., 1:-1] >= x[..., :-2]) & (x[..., 1:-1] > x[..., 2:])
        keep = F.pad(keep, (1, 1)) & (lag >= 13) & (lag <= 71)
        weight = (x - .13 * torch.log2(1 + lag / 13)).masked_fill(~keep, -1.)
        idx = weight.argmax(-1, keepdim=True)
        peak = x.gather(-1, idx)
        voice = ((peak - .53) / .30).clamp(0., 1.) * (idx >= 13)
        margin = (.22 * idx).clamp_min(3.)
        # Limit supervision to the neighborhood of the reference period.
        zone = ((lag - idx).abs() <= margin)

    def moment(a):
        prob = (a * 28.).masked_fill(~zone, -1e4).softmax(-1)
        pos = (prob * lag).sum(-1, keepdim=True).clamp_min(1.)
        strength = (prob * a).sum(-1, keepdim=True)
        return torch.log2(pos) * 12., strength

    true_lag, true_ac = moment(x)
    pred_lag, pred_ac = moment(y)
    err = pred_lag - true_lag
    with torch.no_grad():
        valid = voice * ((pred_ac - .15) / .35).clamp(0., 1.)
        pair = torch.minimum(valid[:, 1:], valid[:, :-1])
        # Avoid optimizing across very fast register jumps.
        pair = pair * (true_lag.diff(dim=1).abs() < .9)
    pitch = (valid * F.smooth_l1_loss(err, torch.zeros_like(err), beta=.3, reduction='none')).mean()
    wobble = (pair * F.smooth_l1_loss(err[:, 1:], err[:, :-1], beta=.10, reduction='none')).mean()
    harmony = (voice * (true_ac - pred_ac - .02).clamp_min(0.)).mean()
    return torch.stack([pitch, wobble, harmony])


if __name__ == "__main__":
    torch.set_num_threads(2)
    t = torch.arange(48000, dtype=torch.float32) / 32000

    def signal(hz, amount):
        phase = (hz * t + amount * torch.sin(2 * torch.pi * 10. * t)) * (2 * torch.pi)
        return (.1 * torch.sin(phase) + .05 * torch.sin(phase * 2)).repeat(2, 1)

    real = signal(245, 0.)
    pure = cycles(real, real)
    sil = cycles(torch.zeros_like(real), torch.zeros_like(real))
    w = signal(245, .75).requires_grad_()
    a = cycles(w, real)
    a.sum().backward()
    assert pure.max() < 1e-6 and sil.max() < 1e-6
    assert torch.isfinite(w.grad).all() and w.grad.norm() > 0
    assert a[0] > .1 and a[1] > .01 and a[1] > cycles(signal(251, 0.), real)[1]
    print("cycle loss test", a.detach().tolist(), float(w.grad.norm()))
