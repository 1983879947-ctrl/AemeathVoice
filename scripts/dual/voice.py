"""Use the shipped R3.1 acoustic model with a separately generated Mandarin reading."""

import io
import json
import os
from pathlib import Path
import re
import sys
import threading

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
import torchaudio

from .reader import Reader
from .resources import checksum, runtime


def bind(root):
    portable = root / "AemeathVoice_Portable"
    folder = portable / "gpt_sovits"
    bert = portable / "models/pretrained/chinese-roberta-wwm-ext-large"
    hubert = portable / "models/pretrained/chinese-hubert-base"
    if not folder.is_dir() or not (hubert / "config.json").is_file():
        raise FileNotFoundError("请先按安装说明准备本机的中文 HuBERT 模型")
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    os.environ.update(
        version="v2", bert_path=str(bert), cnhubert_base_path=str(hubert), hz="25hz"
    )
    return hubert


def load_profiles(root, data):
    from safetensors.torch import load_file

    models = root / "models"
    spec = json.loads((data / "spec.json").read_text("utf-8"))
    description = json.loads((models / "r31/manifest.json").read_text("utf-8"))
    reference = models / "reference/story_301.wav"
    sovits = models / "r31/aemeathR31Pro.pth"
    features = data / "story301.safetensors"
    for file, key in (
        (sovits, "sovits"),
        (reference, "reference"),
        (features, "features"),
    ):
        if checksum(file) != spec[key]:
            raise ValueError(f"文件校验不通过，请重新获取 {file.name}")
    ref = load_file(str(features), device="cpu")
    if (
        ref["mel"].shape != (2 * ref["codes"].numel(), 80)
        or ref["speaker"].shape != (192,)
        or not all(torch.isfinite(t).all() for t in ref.values())
        or not 1 <= ref["codes"].numel() <= 320
        or ref["codes"].min() < 0
        or ref["codes"].max() >= 6561
    ):
        raise ValueError("参考音特征格式不正确")
    return ref, description["transcript"], sovits


def alternate(root, data):
    from safetensors.torch import load_file

    info = json.loads((data / "spec.json").read_text("utf-8"))["reading153"]
    wav = root / "models/reference/story_153.wav"
    features = data / "story153.safetensors"
    if checksum(wav) != info["reference"] or checksum(features) != info["features"]:
        raise ValueError("朗读参考 153 校验不通过")
    codes = load_file(str(features), device="cpu")["codes"]
    if (
        codes.dtype != torch.long
        or codes.ndim != 1
        or not 24 <= codes.numel() <= 320
        or codes.min() < 0
        or codes.max() >= 6561
    ):
        raise ValueError("朗读参考 153 的语义编码有误")
    return info["transcript"], codes


def decoder(sovits):
    from module.models import SynthesizerTrn
    from aemeath_r3 import attach_profile

    ckpt = torch.load(sovits, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    params = dict(cfg["model"])
    if params["version"] != "v2Pro":
        raise ValueError("双模型朗读需要 R3.1 声学模型")
    params["semantic_frame_rate"] = "25hz"
    net = SynthesizerTrn(
        1025, 32, n_speakers=cfg["data"].get("n_speakers", 1), **params
    )
    del net.enc_q
    net.load_state_dict(ckpt["weight"], strict=True)
    attach_profile(net, ckpt["aemeath"])
    return net.eval().requires_grad_(False).cuda().float()


def phones(text):
    from text.cleaner import clean_text
    from text import cleaned_text_to_sequence

    units, _, _ = clean_text(text, "zh", "v2")
    if len(units) < 6:
        units, _, _ = clean_text("。" + text, "zh", "v2")
    ph = cleaned_text_to_sequence(units, "v2")
    if not ph:
        raise ValueError("请提供有效的中文台词")
    return torch.tensor([ph], device="cuda", dtype=torch.long)


def waveform(x):
    from aemeath_quality import level_32k, InvalidPrediction

    if x.ndim != 1 or x.size < 2000 or not np.isfinite(x).all() or abs(x).max() < 0.002:
        raise InvalidPrediction("朗读模型返回空白或异常音频")
    y = level_32k(resample_poly(x, 4, 3))
    # Match the PCM16 handoff used in the experiments without creating a file.
    stream = io.BytesIO()
    sf.write(stream, y, 32000, format="WAV", subtype="PCM_16")
    stream.seek(0)
    return sf.read(stream, dtype="float32")[0]


class DualVoice:
    def __init__(self, root: Path, cache: Path, data: Path, accelerated=True):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("双模型朗读需要支持 bfloat16 的 NVIDIA GPU")
        self.lock = threading.Lock()
        self.root = root
        hubert_path = bind(root)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0")
        from transformers import HubertModel

        torch.backends.cudnn.allow_tf32 = False
        torch.set_num_threads(3)
        ref, transcript, sovits = load_profiles(root, data)
        with runtime(cache) as blank, torch.inference_mode():
            self.reader = Reader(cache, blank, ref, transcript, accelerated)
            text153, tokens153 = alternate(root, data)
            self.reader.add_prompt("153", text153, tokens153)
            # The first 53 speech tokens end at the first verified pause.
            self.reader.add_prompt("short", "你就是太严肃想太多啦。", tokens153[:53])
        self.acoustic = decoder(sovits)
        self.correction = None
        self.pretrained = hubert_path.parent
        self.frontend = (
            HubertModel.from_pretrained(str(hubert_path), local_files_only=True)
            .cuda()
            .eval()
            .requires_grad_(False)
        )

    def correction_model(self):
        if self.correction is None:
            from aemeath_profiles import select_profile
            from aemeath_refiner import load_correction

            profile = select_profile(self.root / "models", "r32")
            self.correction = load_correction(
                profile.refiner, profile.refiner_sha256, profile.correction, "cuda"
            )
        return self.correction

    def map_speech(self, data):
        x = torch.as_tensor(waveform(data), device="cuda")
        y = x * (0.475 / x.abs().max().clamp_min(0.02) + 0.5) * 1145.14
        z = torchaudio.functional.resample(y, 32000, 16000)
        frames = self.frontend(z[None])["last_hidden_state"].transpose(1, 2)
        return self.acoustic.extract_latent(frames)[0, 0].tolist()

    def clause(self, text, seed, stability, noise, reading, adaptive=False):
        from aemeath_quality import InvalidPrediction, checked_prediction, level_32k
        from aemeath_stability import apply_stability

        ph = phones(text)

        def read(current, attempt):
            tokens = self.reader.tokens(text, current, reading)
            if not tokens:
                raise InvalidPrediction("朗读模型未生成有效的语义序列")
            return self.map_speech(self.reader.audio(tokens, current))

        codes, chosen = checked_prediction(read, ph.size(1), seed, mandarin=True)
        torch.manual_seed((chosen + 100) % 2**32)
        net = self.acoustic
        # Transposed CUDA convolutions can otherwise round differently on repeat runs.
        previous = torch.backends.cudnn.deterministic
        try:
            torch.backends.cudnn.deterministic = True
            signal = net.decode(
                torch.tensor([[codes]], device="cuda"),
                ph,
                refer=None,
                style_embedding=net.aemeath_style,
                noise_scale=noise,
                correction=self.correction_model()
                if adaptive and stability != "off"
                else None,
            )
        finally:
            torch.backends.cudnn.deterministic = previous
        raw = signal[0, 0].float().cpu().numpy()
        if not np.isfinite(raw).all() or raw.size < 6400 or abs(raw).max() <= 0.001:
            raise InvalidPrediction("第二阶段的音频异常")
        return level_32k(apply_stability(raw, stability)), chosen

    @torch.inference_mode()
    def say(
        self,
        text,
        seed,
        stability="strong",
        noise=0.28,
        reading="301",
        adaptive=False,
        vocoder="original",
    ):
        from aemeath_quality import split_mandarin, join_32k

        if not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError("无效的随机种子")
        if not 0.0 <= noise <= 0.60:
            raise ValueError("声学噪声系数超出范围")
        if not re.search("[一-鿿]", text) or any(
            s in text for s in ("<|", "|>", "[", "]", "<", ">")
        ):
            raise ValueError("请输入普通中文台词，暂不支持特殊控制标签")
        if stability not in ("strong", "balanced", "light", "off"):
            raise ValueError("无效的稳音设置")
        if reading not in self.reader.prompts:
            raise ValueError("未知朗读参考")
        if vocoder not in ("original", "bigvgan"):
            raise ValueError("未知声码器")
        if vocoder == "bigvgan":
            from aemeath_vocoder import available, rebuild

            if not available(self.pretrained):
                raise ValueError(
                    "请先运行 scripts/prepare_vocoder.py --download 安装声码器"
                )
        output = []
        trace = []
        with self.lock:
            for i, clause in enumerate(split_mandarin(text)):
                data, chosen = self.clause(
                    clause, (seed + i) % 2**32, stability, noise, reading, adaptive
                )
                output.append((clause, data))
                trace.append(chosen)
            wav = join_32k(output)
            if vocoder == "bigvgan":
                wav = rebuild(wav, 32000, self.pretrained, "cuda")
        return wav, trace
