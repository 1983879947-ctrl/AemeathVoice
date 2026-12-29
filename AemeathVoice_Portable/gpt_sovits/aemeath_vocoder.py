"""Optional, offline BigVGAN synthesis for R3 Mandarin WAVs.

Only the separately installed, verified NVIDIA weights are used. No files are
downloaded here. No voiced/unvoiced cuts and no crossfading of unrelated takes.
"""

from functools import lru_cache
import hashlib
import os
from pathlib import Path
import threading

CONFIG = "models--nvidia--bigvgan_v2_24khz_100band_256x"
REVISION = "c329ede9e9bbc100ddf5c91e2330a61921262370"
FILES = {
    "config.json": (
        1402,
        "d77e2c96583ca2296ac112a56ec7cc6bd5da4bf7681ceff18448bedc4fcf6512",
    ),
    "bigvgan_generator.pt": (
        450088331,
        "6f9c5715550c9d0f11159ceb8935638da5aeb19e27d1e63677632df095e376f5",
    ),
}
_LOCK = threading.Lock()


def location(pretrained):
    return (
        Path(os.environ.get("AEMEATH_VOCODER_DIR", Path(pretrained) / CONFIG))
        .expanduser()
        .resolve()
    )


def check(folder):
    for name, (size, sha) in FILES.items():
        path = folder / name
        if not path.is_file() or path.stat().st_size != size:
            raise FileNotFoundError(
                f"缺少或未完整安装 {name}，请运行 scripts/prepare_vocoder.py"
            )
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError(f"校验失败 {name}，请重新安装 BigVGAN")
    return True


@lru_cache(maxsize=4)
def _verified(folder, signature):
    return check(folder)


def available(pretrained):
    try:
        folder = location(pretrained)
        stamps = [(folder / name).stat() for name in FILES]
        return _verified(folder, tuple((s.st_size, s.st_mtime_ns) for s in stamps))
    except (ValueError, OSError):
        return False


@lru_cache(maxsize=1)
def _model(folder, device):
    import torch
    from BigVGAN.bigvgan import BigVGAN, load_hparams_from_json

    check(folder)
    cfg = load_hparams_from_json(folder / "config.json")
    if (cfg.sampling_rate, cfg.num_mels, cfg.hop_size, cfg.n_fft) != (
        24000,
        100,
        256,
        1024,
    ):
        raise ValueError("BigVGAN 采样配置异常")
    net = BigVGAN(cfg)
    checkpoint = torch.load(
        folder / "bigvgan_generator.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    state = checkpoint["generator"]
    if "conv_pre.weight_g" in state:
        net.load_state_dict(state, strict=True)
        net.remove_weight_norm()
    else:
        net.remove_weight_norm()
        net.load_state_dict(state, strict=True)
    return net.eval().to(device).float().requires_grad_(False)


def _blocks(net, features):
    import torch

    if features.size(2) <= 520:
        return net(features)[:, 0]
    # Retain 46 mel frames of context on either side of each 384-frame block.
    parts = []
    for j in range(0, features.size(2), 384):
        a = max(0, j - 46)
        b = min(features.size(2), j + 384 + 46)
        part = net(features[:, :, a:b])[:, 0]
        parts.append(part[:, 256 * (j - a) : 256 * (j + 384 - a)])
    return torch.cat(parts, dim=1)


def _decode(net, x):
    from torch.nn import functional as F
    from torchaudio.functional import resample
    from module.mel_processing import mel_spectrogram_torch

    audio = resample(x, 32000, 24000)
    pad = 1536
    end = (-audio.size(-1)) % 256
    m = mel_spectrogram_torch(
        F.pad(audio, (pad, pad + end)),
        1024,
        100,
        24000,
        256,
        1024,
        0,
        None,
        center=False,
    )
    y = _blocks(net, m)[:, pad : pad + audio.size(-1)]
    return resample(y, 24000, 32000)[:, : x.size(-1)]


def rebuild(audio, sr, pretrained, device):
    """Regenerate a complete take after draft selection, preserving the sample count."""
    from aemeath_quality import level_32k, InvalidPrediction
    import torch
    import numpy as np

    if (
        sr != 32000
        or audio.ndim != 1
        or audio.size < 6400
        or not np.isfinite(audio).all()
    ):
        raise ValueError("需要有效的 32 kHz 单声道语音")
    # Match the PCM16 handoff used during measurement, in memory.
    x = (
        np.floor(np.clip(audio, -1.0, 32767 / 32768) * 32768.0).astype(np.float32)
        / 32768.0
    )
    with _LOCK, torch.inference_mode():
        # Preserve the caller's RNG state on first load and keep precision changes local.
        with torch.random.fork_rng(devices=[]):
            net = _model(location(pretrained), str(device))
        before = (torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic)
        try:
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.deterministic = True
            out = _decode(net, torch.as_tensor(x[None], device=device))[0].cpu().numpy()
        finally:
            torch.backends.cudnn.allow_tf32, torch.backends.cudnn.deterministic = before
    if (
        out.shape != audio.shape
        or not np.isfinite(out).all()
        or not 0.001 < abs(out).max() < 1.10
    ):
        raise InvalidPrediction("声码器重建失败，请切回原始波形重试")
    return level_32k(out)
