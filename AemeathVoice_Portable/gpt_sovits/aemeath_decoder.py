"""Apply a verified residual to the last three stages of the MX3 decoder."""

import hashlib
import math
from pathlib import Path

import torch
from safetensors.torch import load_file

_BASE = "74ab8bc755ad458d19817e936590c0f27baec432aabd70d59bbfe9842b0a9a82"


def _check_file(path, digest, limit):
    file = Path(path)
    if not file.is_file() or not 1 < file.stat().st_size <= limit:
        raise ValueError(f"权重文件不存在或大小错误 {file.name}")
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"权重校验失败 {file.name}")


def _subset(decoder):
    names = ["conv_post."]
    names.extend(f"ups.{i}." for i in range(2, 5))
    names.extend(f"resblocks.{i}." for i in range(6, 15))
    return {
        name: t
        for name, t in decoder.named_parameters()
        if name.startswith(tuple(names))
    }


@torch.no_grad()
def apply_decoder(decoder, profile):
    if profile.decoder is None:
        return
    scale = profile.decoder_scale
    if (
        type(scale) not in (int, float)
        or not math.isfinite(scale)
        or not 0 < scale <= 2
    ):
        raise ValueError("解码器更新强度超出范围")
    marker = (profile.decoder_sha256, scale)
    previous = getattr(decoder, "aemeath_update", None)
    if previous is not None:
        if previous != marker:
            raise RuntimeError("此解码器已经加载其他参数，请重启服务切换版本")
        return
    _check_file(profile.sovits, _BASE, 150 * 1024 * 1024)
    _check_file(profile.decoder, profile.decoder_sha256, 4 * 1024 * 1024)
    residual = load_file(str(profile.decoder), device="cpu")
    params = _subset(decoder)
    if (
        set(params) != set(residual)
        or len(params) != 172
        or sum(t.numel() for t in params.values()) != 752512
    ):
        raise ValueError("解码器参数与当前声学模型不匹配")
    # Validate every tensor and compute the full update before touching any parameters.
    changes = {}
    for key, p in params.items():
        v = residual[key]
        if (
            p.dtype != torch.float32
            or v.dtype != torch.float32
            or p.shape != v.shape
            or not bool(torch.isfinite(v).all())
        ):
            raise ValueError(f"解码器权重异常 {key}")
        changes[key] = torch.add(p, v.to(p.device), alpha=scale)
    if not bool(torch.stack([torch.isfinite(x).all() for x in changes.values()]).all()):
        raise ValueError("解码器更新后数值异常")
    for key, p in params.items():
        p.copy_(changes[key])
    decoder.aemeath_update = marker
