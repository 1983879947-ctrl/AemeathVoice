"""Small spectrogram critics for adversarial speech texture training.

Use local log magnitude and consecutive frame phase agreement. The critics
are discarded at export. Add a soft feature-matching term on aligned crops.
"""

import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm


class Critic(nn.Module):
    def __init__(self, fft):
        super().__init__()
        self.fft = fft
        self.hop = fft // 4
        self.register_buffer("window", torch.hann_window(fft))
        phase = torch.arange(fft // 2 + 1).remainder(4) * (-0.5 * math.pi)
        self.register_buffer(
            "rotate", torch.polar(torch.ones_like(phase), phase)[None, :, None]
        )
        self.layers = nn.ModuleList()
        ch = 3
        for width, stride in [
            (24, (2, 1)),
            (32, (2, 2)),
            (48, (2, 1)),
            (64, (2, 2)),
            (80, (2, 2)),
        ]:
            self.layers.append(
                spectral_norm(nn.Conv2d(ch, width, (5, 3), stride, padding=(2, 1)))
            )
            ch = width
        self.head = spectral_norm(nn.Conv2d(ch, 1, (3, 3), padding=1))

    def features(self, y):
        x = 0.1 * y / (y.square().mean(-1, keepdim=True) + 1.0e-5).sqrt()
        s = torch.stft(
            x, self.fft, self.hop, window=self.window, return_complex=True, center=False
        )
        s = s * (512.0 / self.fft) ** 0.5
        # Downweight phase in low energy bins.
        amp = s.abs()
        log = (torch.log(amp + 0.012) + 1.5) * 0.5
        unit = s / (amp + 0.035)
        cross = unit[..., 1:] * unit[..., :-1].conj() * self.rotate
        return torch.stack([log[..., 1:], cross.real, cross.imag], 1)

    def forward(self, x):
        values = []
        for block in self.layers:
            x = F.leaky_relu(block(x), 0.2)
            values.append(x)
        return self.head(x), values


class Texture(nn.Module):
    def __init__(self, ffts=(384, 1280)):
        super().__init__()
        self.units = nn.ModuleList([Critic(n) for n in ffts])

    def learn(self, output, record, optimizer, weight=1.0):
        """One discriminator update, then evaluate the current generator."""
        assert record.shape == output.shape and record.ndim == 2
        if not torch.is_grad_enabled():
            raise RuntimeError("train only")
        self.train().requires_grad_(True)
        optimizer.zero_grad(set_to_none=True)
        views = [
            net.features(torch.cat([record.detach(), output], 0)) for net in self.units
        ]
        errors = []
        for net, v in zip(self.units, views):
            scores, _ = net(v.detach())
            real, fake = scores.chunk(2, 0)
            score = F.relu(1.0 - real).mean() + F.relu(1.0 + fake).mean()
            errors.append(score + 0.005 * scores.square().mean())
        dl = torch.stack(errors).mean()
        if weight > 0:
            dl.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3.0, error_if_nonfinite=True)
            optimizer.step()

        self.eval().requires_grad_(False)
        losses = []
        for net, v in zip(self.units, views):
            scores, values = net(v)
            real, fake = scores.chunk(2, 0)
            # Sufficient when the synthesized score approaches the paired real patch.
            adv = F.softplus(real.detach() - fake).mean()
            terms = []
            for value in values:
                a, b = value.chunk(2, 0)
                a = a.detach()

                def desc(t):
                    # Pool over time and short frequency intervals, not the entire band.
                    return F.adaptive_avg_pool2d(t, (min(t.size(2), 8), 2))

                scale = a.abs().mean().clamp_min(0.025)
                terms.append((desc(a) - desc(b)).abs().mean() / scale)
            feat = torch.stack(terms).mean()
            losses.append(
                torch.stack([adv, feat, real.detach().mean(), fake.detach().mean()])
            )
        return torch.cat([dl.detach().view(1), torch.stack(losses).mean(0)])


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(7143)
    net = Texture()
    optim = torch.optim.AdamW(net.parameters(), lr=0.0002, betas=(0.7, 0.99))
    wave = torch.randn(2, 16000) * 0.05
    for i in range(4):
        x = (
            (wave if i == 0 else wave + 0.025 * torch.randn_like(wave))
            .detach()
            .requires_grad_()
        )
        scores = net.learn(x, wave, optim)
        if i == 0:
            assert abs(float(scores[2].detach())) < 1.0e-5
        (scores[1] + scores[2]).backward()
        assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    print(
        "texture",
        sum(p.numel() for p in net.parameters()),
        scores.detach().tolist(),
        float(x.grad.norm()),
        flush=True,
    )
