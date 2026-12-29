"""Local Mandarin acoustic correction between the flow and waveform decoder."""

from pathlib import Path
import hashlib
import numpy as np
from scipy import ndimage as nd
import torch
from torch import nn
from aemeath_stability import pitch_track


class Refiner(nn.Module):
    def __init__(self, channels=192, hidden=112):
        super().__init__()
        self.register_buffer("center", torch.zeros(1, channels, 1))
        self.register_buffer("scale", torch.ones(1, channels, 1))
        self.stem = nn.Conv1d(channels, hidden, 1)
        self.window = nn.Sequential(
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, 5, padding=4, dilation=2),
        )
        self.out = nn.Sequential(nn.SiLU(), nn.Conv1d(hidden, channels, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, z, amount=1.0):
        x = ((z - self.center) / self.scale).clamp(-4.0, 4.0)
        h = self.stem(x)
        delta = self.out(h + self.window(h))
        return z + amount * (0.40 * torch.tanh(delta / 0.40)) * self.scale


def smooth_mask(raw, frames, base, amount):
    """Taper both ends of continuous voiced runs and avoid imposing constant pitch."""
    t, p, q = pitch_track(raw)
    confidence = ((q - 0.48) / 0.31).clip(0.0, 1.0)
    use = np.flatnonzero(q > 0.51)
    scale = np.zeros(len(t), dtype=np.float32)
    if len(use) >= 11:
        split = (
            np.flatnonzero((np.diff(use) > 1) | (np.abs(np.diff(p[use])) > 1.75)) + 1
        )
        for part in np.split(use, split):
            if len(part) < 7:
                continue
            points = p[part]
            idx = np.arange(len(points))
            taper = np.minimum(idx, idx[::-1])
            safe = np.minimum(0.90, taper / 3.0) + 0.1
            line = np.linspace(points[0], points[-1], len(points))
            x = points - line
            e = np.abs(nd.gaussian_filter1d(x, 5.0) - x)
            dd = np.r_[0.0, np.abs(np.diff(x, n=2)), 0.0]
            deviation = nd.gaussian_filter1d(np.minimum(1.4, e), 3.3)
            acc = nd.gaussian_filter1d(np.minimum(0.68, dd), 4.0)
            jitter = 0.58 * np.clip(
                (deviation - 0.033) / 0.28, 0.0, 1.0
            ) + 0.42 * np.clip((acc - 0.033) / 0.18, 0.0, 1.0)
            weak = np.clip((0.97 - q[part]) / 0.32, 0.0, 1.0)
            v = 0.3 + 0.48 * jitter + 0.22 * weak
            scale[part] = confidence[part] * v * safe
    curve = nd.gaussian_filter1d(scale, 3.6)
    line = np.interp((np.arange(frames) + 0.5) * 640, t, curve, left=0.0, right=0.0)
    return np.clip(base + (amount - base) * line, 0.0, 1.7).astype("float32")


class Correction:
    def __init__(self, core, base, amount):
        self.core = core
        self.base = float(base)
        self.amount = float(amount)

    def render(self, decoder, z, ge):
        if z.ndim != 3 or z.shape[:2] != (1, 192):
            raise ValueError("稳音模型需要一段 192 通道的声学特征")
        raw = decoder(z, g=ge)
        if z.shape[-1] < 10:
            return raw
        x = raw[0, 0].detach().float().cpu().numpy()
        if x.shape != (z.shape[-1] * 640,) or not np.isfinite(x).all():
            raise ValueError("解码器返回的长度或数值异常")
        mask = smooth_mask(x, z.shape[-1], self.base, self.amount)
        curve = torch.as_tensor(mask, device=z.device)[None, None, :]
        revised = self.core(z.float(), curve).to(z)
        return decoder(revised, g=ge)


def load_correction(path, digest, params, device):
    from safetensors.torch import load_file

    path = Path(path)
    if (
        path.stat().st_size > 1024 * 1024
        or hashlib.sha256(path.read_bytes()).hexdigest() != digest
    ):
        raise ValueError("稳音权重校验失败，请重新获取模型文件")
    amount, base = params.get("amount"), params.get("base")
    if (
        params.get("version") != 1
        or params.get("mode") != "strained"
        or not all(type(v) in (int, float) for v in (base, amount))
        or not 0 <= base <= amount <= 1.7
    ):
        raise ValueError("稳音模型的参数无效")
    weights = load_file(str(path), device="cpu")
    with torch.random.fork_rng(devices=[]):
        net = Refiner()
    if any(
        t.dtype != torch.float32 or not torch.isfinite(t).all()
        for t in weights.values()
    ):
        raise ValueError("稳音权重包含异常值")
    net.load_state_dict(weights, strict=True)
    if torch.any(net.scale <= 0):
        raise ValueError("稳音模型的归一化参数无效")
    return Correction(
        net.to(device=device, dtype=torch.float32).eval().requires_grad_(False),
        base,
        amount,
    )
