"""Speech contour and envelope errors with confidence weighting for 32 kHz mono signals."""
import torch
import torch.nn.functional as F
from period_loss import cycle_ac
from prior_loss import unit_rms, mag

def contour(x):
    a = cycle_ac(unit_rms(x))
    axis = torch.arange(81, device=a.device, dtype=a.dtype)
    with torch.no_grad():
        maxima = F.pad((a[..., 1:-1] > a[..., :-2]) & (a[..., 1:-1] >= a[..., 2:]), (1, 1))
        allowed = maxima & (axis >= 13) & (axis <= 71)
        rank = (a - .08 * torch.log2(axis.clamp_min(12) / 13.)).masked_fill(~allowed, -1.)
        i = rank.argmax(-1, keepdim=True)
        valid = (i > 0).squeeze(-1)
        weight = ((a.gather(-1, i).squeeze(-1) - .47) / .30).clamp(0., 1.) * valid
        region = (axis - i).abs() <= (.115 * i).clamp_min(2.)
    place = ((a * 42.).masked_fill(~region, -1.e4).softmax(-1) * axis).sum(-1)
    pitch = 12 * torch.log2(8000. / (place.clamp_min(10.) * 240.))
    return pitch, weight


def match_contours(hat, target):
    length = len(hat)
    v, w = contour(torch.cat([hat, target]))
    y, t = v.split(length)
    err = y - t
    with torch.no_grad():
        w = w[:length] * w[length:] * ((7.5 - err.abs()) / 2.5).clamp(0., 1.)
        # Average only over reliable samples. Rapid jumps often mean that the pitch tracker changed registers.
        continuous = ((y.diff(dim=1).abs() < 1.8) & (t.diff(dim=1).abs() < 1.8))
        pair = torch.minimum(w[:, 1:], w[:, :-1]) * continuous
        triple = torch.minimum(pair[:, 1:], pair[:, :-1])

    def robust(z, beta):
        return F.smooth_l1_loss(z, torch.zeros_like(z), beta=beta, reduction='none')
    def avg(z, window):
        return F.avg_pool1d(z[:, None], window, 2).squeeze(1)

    # Match the mid-term trajectory and absolute location of stable vowels.
    mass = avg(w, 31)
    trend = avg(err * w, 31) / (mass + .01)
    location = (robust(trend, .80) * mass).mean()
    # Large, natural changes need no penalty if they occur in the recording too.
    y2 = y.diff(n=2, dim=1).abs()
    t2 = t.diff(n=2, dim=1).abs()
    excess = (triple * (y2 - 1.12 * t2 - .035).clamp_min(0.)).mean()
    change = (pair * robust(err.diff(dim=1), .25)).mean()
    return torch.stack([location, excess, change])


def energy_losses(hat, target):
    # The short-time frame energy is too sensitive to harmonic phase below about 15 ms.
    x = unit_rms(torch.cat([hat, target]))
    a = F.avg_pool1d(x.square()[:, None], 640, 160).squeeze(1)
    db = .5 * (a + 1.e-5).log()
    y, t = db.chunk(2)
    with torch.no_grad():
        w = ((t + 4.35) / 1.6).clamp(0., 1.)
        pair = torch.minimum(w[:, 1:], w[:, :-1])
    y1, t1 = y.diff(dim=1).abs(), t.diff(dim=1).abs()
    # Allow rapid attack and decay. Penalize excess roughness in the central vowel.
    flicker = (pair * (y1 - t1 - .02).clamp_min(0.)).mean()
    spec = mag(x, 1024).square()
    b = torch.stack([spec[..., lo:hi].sum(-1) for lo, hi in (
        (3, 11), (11, 20), (20, 40), (40, 80), (80, 120), (120, 186), (186, 255), (255, 352), (352, 450))], -1)
    b = b / (b.sum(-1, keepdim=True) + .15)
    bands = .5 * (1.e-5 + b).log()
    # Compare colour over phrases. Silence-dominated frames have little weight.
    loud = spec[..., 3:310].sum(-1, keepdim=True).detach().clamp(0., 20.) / 20.
    avg = (bands * loud).sum(1) / (loud.sum(1) + .001)
    p, q = avg.chunk(2)
    return torch.stack([flicker, F.smooth_l1_loss(p, q, beta=.35)])


def expressive(hat, target):
    return torch.cat([match_contours(hat, target), energy_losses(hat, target)])


if __name__ == '__main__':
    torch.set_num_threads(2)
    t = torch.arange(63520) / 32000.
    def sample(freq, fluct=0., wobble=0.):
        hz = freq + 32. * (t - 1.) + wobble * torch.sin(t * 2. * torch.pi * 13)
        phase = 2. * torch.pi * hz.cumsum(0) / 32000.
        a = (.19 + fluct * torch.sin(t * 2. * torch.pi * 22)) * (phase.sin() + .32 * (phase * 2.).sin())
        return a.repeat(2, 1)
    ref = sample(250.)
    equal = expressive(ref, ref)
    silent = expressive(torch.zeros_like(ref), torch.zeros_like(ref))
    x = sample(268., .07, 12.).requires_grad_()
    errors = expressive(x, ref)
    errors.sum().backward()
    print('control', equal.tolist(), silent.tolist())
    print('different', errors.tolist(), 'gradient', float(x.grad.norm()))
    assert float(equal.max()) < 1.e-6 and float(silent.max()) < 1.e-6
    assert errors[0] > .2 and errors[3] > .01 and errors.min() >= 0
    assert x.grad.isfinite().all() and x.grad.norm() > 0
