"""Shared model selection for the source and portable entry points."""
from dataclasses import dataclass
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

    @property
    def sampling(self):
        return dict(top_k=self.top_k, top_p=self.top_p, temperature=self.temperature)


def r3_info(models):
    manifest = models / "r3" / "manifest.json"
    if not manifest.is_file():
        return None
    data = json.loads(manifest.read_text(encoding="utf-8"))
    for key in ("gpt", "sovits", "reference"):
        name = data[key]
        if not name or name in (".", "..") or "/" in name or "\\" in name or ":" in name:
            raise ValueError(f"R3 清单的 {key} 应为文件名")
    return data


def select_profile(models, variant="auto"):
    if variant not in ("auto", "original", "r2", "r3"):
        raise ValueError("AEMEATH_VARIANT 应为 auto、r3、r2 或 original")
    if variant in ("auto", "r3"):
        r3 = r3_info(models)
        if r3:
            return VoiceProfile(
                r3["model"], "r3", models / "r3" / r3["gpt"], models / "r3" / r3["sovits"],
                models / "reference" / r3["reference"], r3["version"], **r3["sampling"]
            )
        if variant == "r3":
            raise FileNotFoundError("缺少 models/r3/manifest.json，请更新仓库并执行 git lfs pull")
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
