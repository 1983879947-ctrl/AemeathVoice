"""Shared model selection for the source and portable entry points."""
from dataclasses import dataclass, field
import hashlib
import re
import json
from pathlib import Path


@dataclass(frozen=True)
class VoiceProfile:
    name: str
    variant: str
    gpt: Path
    sovits: Path
    reference: Path
    version: str = "v2"
    top_k: int = 20
    top_p: float = 0.6
    temperature: float = 0.6
    stability: str = "off"
    deliveries: dict = field(default_factory=dict, compare=False, repr=False)

    refiner: Path | None = None
    refiner_sha256: str = ""
    correction: dict = field(default_factory=dict, compare=False, repr=False)
    decoder: Path | None = None
    decoder_sha256: str = ""
    decoder_scale: float = 0.0

    def delivery(self, key, language, custom=False):
        if key == "default":
            return None
        if language != "zh" or custom:
            raise ValueError("预设语气仅适用于默认参考录音的中文合成")
        if key not in self.deliveries:
            raise ValueError("当前模型没有这个语气预设")
        return self.deliveries[key]

    @property
    def r3_family(self):
        return self.variant in ("r3", "r31", "r32", "r33")

    @property
    def sampling(self):
        return dict(top_k=self.top_k, top_p=self.top_p, temperature=self.temperature)


def r3_info(models, variant="r3"):
    if variant not in ("r3", "r31", "r32", "r33"):
        raise ValueError("无效的 R3 系列配置")
    manifest = models / variant / "manifest.json"
    if not manifest.is_file():
        return None
    data = json.loads(manifest.read_text(encoding="utf-8"))
    for key in ("gpt", "sovits", "reference"):
        name = data[key]
        if (not isinstance(name, str) or not name or name in (".", "..")
                or "/" in name or "\\" in name or ":" in name):
            raise ValueError(f"{variant} 清单的 {key} 应为文件名")
    if data.get("gpt_source", variant) not in (variant, "r3"):
        raise ValueError("无效的 GPT 来源")
    if variant in ("r32", "r33"):
        if (data.get("sovits_source") != "r31" or data.get("prosody_source") != "r31"
                or data.get("gpt_source") != "r3" or data.get("refiner") != "refiner.safetensors"):
            raise ValueError("共享声学模型配置无效")
        sha = data.get("sha256", {}).get(data["refiner"])
        if (not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha)
                or not isinstance(data.get("correction"), dict)):
            raise ValueError("稳音模型清单不完整")
    if variant == "r33":
        gain = data.get("decoder_scale")
        digest = data.get("sha256", {}).get("decoder.safetensors")
        if (data.get("decoder") != "decoder.safetensors" or data.get("refiner_source") != "r32"
                or type(gain) not in (float, int) or not 0 < gain <= 2
                or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)):
            raise ValueError("解码器清单无效")
    if data.get("stability", "off") not in ("off", "light", "balanced", "strong"):
        raise ValueError("无效的音高稳定档位")
    return data


def _deliveries(folder, checksum):
    if not checksum:
        return {}
    source = folder / "prosody.json"
    content = source.read_text(encoding="utf-8")
    if hashlib.sha256(content.encode("utf-8")).hexdigest() != checksum:
        raise ValueError("语气预设文件校验失败，请重新获取模型目录")
    data = json.loads(content)
    if data.get("version") != 1 or not isinstance(data.get("entries"), dict):
        raise ValueError("语气配置格式无效")
    for name, item in data["entries"].items():
        if not re.fullmatch("[a-z][a-z0-9_]{0,23}", name) or name == "default":
            raise ValueError("语气预设名称无效")
        if not isinstance(item, dict) or not all(
            isinstance(item.get(k), str) and 0 < len(item[k].strip()) <= limit
            for k, limit in (("label", 16), ("text", 128))
        ):
            raise ValueError("语气预设的名称或提示文本无效")
        codes = item.get("codes")
        if (not isinstance(codes, list) or not 24 <= len(codes) <= 320
                or not all(type(symbol) is int and 0 <= symbol < 1024 for symbol in codes)):
            raise ValueError("语气预设的语义序列无效")
    return data["entries"]


def _r3_profile(models, variant):
    data = r3_info(models, variant)
    if data:
        shared = models / ("r31" if variant in ("r32", "r33") else variant)
        extra = {}
        if variant in ("r32", "r33"):
            extra = dict(refiner=models / "r32" / data["refiner"],
                         refiner_sha256=data["sha256"][data["refiner"]],
                         correction=data["correction"])
        if variant == "r33":
            extra.update(decoder=models / variant / data["decoder"],
                         decoder_sha256=data["sha256"][data["decoder"]],
                         decoder_scale=data["decoder_scale"])
        return VoiceProfile(
            data["model"], variant, models / data.get("gpt_source", variant) / data["gpt"],
            shared / data["sovits"], models / "reference" / data["reference"],
            data["version"], stability=data.get("stability", "off"),
            deliveries=_deliveries(shared, data.get("prosody_sha256")), **extra,
            **data["sampling"]
        )


def _available(profile):
    return profile is not None and all(
        path.is_file() and path.stat().st_size > 1024
        for path in (profile.gpt, profile.sovits, profile.reference, profile.refiner, profile.decoder) if path is not None
    )


def select_profile(models, variant="auto"):
    if variant not in ("auto", "original", "r2", "r3", "r31", "r32", "r33"):
        raise ValueError("AEMEATH_VARIANT 应为 auto、r33、r32、r31、r3、r2 或 original")
    if variant in ("auto", "r33", "r32", "r31", "r3"):
        if variant == "auto":
            latest = _r3_profile(models, "r31")
            if _available(latest):
                return latest
            previous = _r3_profile(models, "r3")
            if latest is not None and not _available(previous):
                return latest
            if previous is not None:
                return previous
        else:
            selected = _r3_profile(models, variant)
            if selected is None:
                raise FileNotFoundError(f"缺少 models/{variant}/manifest.json，请更新仓库并执行 git lfs pull")
            return selected
    if variant in ("auto", "r2"):
        for dirname in ("r2", "local_r2"):
            root = models / dirname
            if (root / "manifest.json").is_file():
                return VoiceProfile(
                    "aemeath-r2-s1e4-s2e8", "r2", root / "aemeathR2-e4.ckpt",
                    root / "aemeathR2_e8_s368.pth", models / "reference" / "story_153.wav",
                )
        if variant == "r2":
            raise FileNotFoundError("缺少 R2 模型清单，请更新仓库并执行 git lfs pull")
    return VoiceProfile(
        "aemeath-e20", "original", models / "s1" / "aemeath-e20.ckpt",
        models / "s2" / "aemeath_e20.pth", models / "reference" / "basic_121029.wav",
    )
