"""爱弥斯语音 API 服务（FastAPI + GPT-SoVITS）

相对路径版本——专为 AemeathVoice_Portable 自包含分发设计：
- 启动后会自动找同级的 gpt_sovits/ 推理代码和 models/ 模型
- 不依赖任何外部环境变量

用法：
    python inference_api.py                 # 启动 API，监听 127.0.0.1:9880
    python inference_api.py --port 9881
"""
import os
import sys
import io
import time
import json
import shutil
import argparse
import logging
import secrets
import traceback
from pathlib import Path
from typing import Literal, Optional

# ============== 路径解析（关键！）==============
# __file__ = .../api/inference_api.py（主仓库）或 .../AemeathVoice_Portable/api/inference_api.py（精简版）
# ROOT = 脚本的爷爷目录（兼容两种布局）
ROOT = Path(__file__).resolve().parent.parent

# 自动检测 GPT-SoVITS 路径
GPT_SOVITS_DIR_CANDIDATES = [
    ROOT / "gpt_sovits",
    ROOT / "AemeathVoice_Portable" / "gpt_sovits",
    ROOT.parent / "AemeathVoice_Portable" / "gpt_sovits",  # 旧版兼容
]
GPT_SOVITS_DIR = next((p for p in GPT_SOVITS_DIR_CANDIDATES if p.exists()), GPT_SOVITS_DIR_CANDIDATES[0])

# 模型路径：EXE 同目录优先
def _exe_root():
    """如果运行在 PyInstaller 打包模式，返回 EXE 同目录
    通过检查 sys._MEIPASS（PyInstaller 特有）或 _internal 目录存在性来判断
    """
    meipass = getattr(sys, '_MEIPASS', None)
    if meipass:
        return Path(meipass).parent
    if (ROOT / "_internal" / "AV").exists() or "_internal" in str(ROOT):
        return ROOT.parent.parent
    return None

_exe_root = _exe_root()
MODELS_DIR_CANDIDATES = [
    _exe_root / "models" if _exe_root else None,
    _exe_root / "AemeathVoice_Portable" / "models" if _exe_root else None,
    ROOT.parent / "models" if any((ROOT.parent / "models" / d / "manifest.json").is_file() for d in ("r2", "r3", "r31", "r32")) else None,
    ROOT / "models",
    ROOT / "AemeathVoice_Portable" / "models",
    ROOT.parent / "AemeathVoice_Portable" / "models",
]
MODELS_DIR_CANDIDATES = [p for p in MODELS_DIR_CANDIDATES if p is not None]
MODELS_DIR = next((p for p in MODELS_DIR_CANDIDATES if p.exists()), MODELS_DIR_CANDIDATES[0])
PRETRAINED_DIR_CANDIDATES = [
    MODELS_DIR / "pretrained",
    MODELS_DIR.parent / "AemeathVoice_Portable" / "models" / "pretrained",
    ROOT.parent.parent / "models" / "pretrained" if _exe_root else None,
]
PRETRAINED_DIR_CANDIDATES = [p for p in PRETRAINED_DIR_CANDIDATES if p is not None]
PRETRAINED_DIR = next((p for p in PRETRAINED_DIR_CANDIDATES if p.exists()), PRETRAINED_DIR_CANDIDATES[0])

# ============== 添加 GPT-SoVITS 路径 ==============
sys.path.insert(0, str(GPT_SOVITS_DIR))

# ============== 兼容补丁（同 aemeath_say.py）==============
import jieba as _jieba
import jieba.posseg as _psg
_jieba.setLogLevel = lambda level: None
sys.modules['jieba_fast'] = _jieba
sys.modules['jieba_fast.posseg'] = _psg

# 预创建 nltk cmudict
NLTK_TARGET = Path.home() / "AppData" / "Roaming" / "nltk_data"
NLTK_CORPORA = NLTK_TARGET / "corpora"
NLTK_CMUDICT = NLTK_CORPORA / "cmudict"
SOURCE_CMUDICT = GPT_SOVITS_DIR / "text" / "cmudict.rep"

if not NLTK_CMUDICT.exists():
    try:
        NLTK_CORPORA.mkdir(parents=True, exist_ok=True)
        NLTK_CMUDICT.mkdir(parents=True, exist_ok=True)
        if SOURCE_CMUDICT.exists():
            shutil.copy(SOURCE_CMUDICT, NLTK_CMUDICT / "cmudict")
            logging.info(f"✅ 预创建 nltk cmudict: {NLTK_CMUDICT}")
    except Exception as e:
        logging.warning(f"⚠️ 无法预创建 nltk cmudict: {e}")

# **必须在 import nltk 之前**设置 NLTK_DATA 环境变量（nltk 启动时会读）
os.environ["NLTK_DATA"] = str(NLTK_TARGET)

# PyTorch 2.6+ 兼容
import pathlib
import torch
torch.serialization.add_safe_globals([pathlib.WindowsPath, pathlib.Path])

# 设置 GPT-SoVITS 期望的环境变量（在 import 之前）
os.environ["version"] = os.environ.get("version", "v2")
os.environ["bert_path"] = str(PRETRAINED_DIR / "chinese-roberta-wwm-ext-large")
os.environ["cnhubert_base_path"] = str(PRETRAINED_DIR / "chinese-hubert-base")

from aemeath_profiles import r3_info, select_profile

PROFILE = select_profile(MODELS_DIR, os.environ.get("AEMEATH_VARIANT", "auto"))
GPT_MODEL = PROFILE.gpt
SOVITS_MODEL = PROFILE.sovits
REF_AUDIO = PROFILE.reference
MODEL_NAME = PROFILE.name

if GPT_MODEL.exists():
    os.environ["gpt_path"] = str(GPT_MODEL)
if SOVITS_MODEL.exists():
    os.environ["sovits_path"] = str(SOVITS_MODEL)


# ============== GPT-SoVITS 切到 cwd ==============
# 很多 GPT-SoVITS 代码用相对路径，所以 chdir
os.chdir(GPT_SOVITS_DIR)

# ============== FastAPI 应用 ==============
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field

app = FastAPI(
    title="Aemeath Voice API",
    description="爱弥斯语音克隆模型 HTTP 服务",
    version="1.3.0",
)

# 全局模型
_tts_model = None
_i18n = None
_device = "cpu"
_is_half = False


def init_model():
    """启动时加载模型（一次性 ~15-30s）"""
    global _tts_model, _i18n, _device, _is_half

    logging.info("=" * 60)
    logging.info("🚀 Aemeath Voice API 启动中...")
    logging.info("=" * 60)
    logging.info(f"  ROOT: {ROOT}")
    logging.info(f"  GPT-SoVITS: {GPT_SOVITS_DIR}")
    logging.info(f"  Models: {MODELS_DIR}")
    logging.info(f"  Pretrained: {PRETRAINED_DIR}")
    logging.info(f"  GPT 模型: {GPT_MODEL}")
    logging.info(f"  SoVITS 模型: {SOVITS_MODEL}")
    logging.info(f"  参考音频: {REF_AUDIO}")

    # 检查文件存在
    for weight in (GPT_MODEL, SOVITS_MODEL):
        if weight.is_file() and weight.stat().st_size < 1024:
            raise RuntimeError(f"{weight.name} 可能是 LFS 指针，请在仓库根目录执行 git lfs pull")
    if not GPT_MODEL.exists():
        raise FileNotFoundError(f"GPT 模型不存在: {GPT_MODEL}")
    if not SOVITS_MODEL.exists():
        raise FileNotFoundError(f"SoVITS 模型不存在: {SOVITS_MODEL}")
    if not REF_AUDIO.exists():
        raise FileNotFoundError(f"参考音频不存在: {REF_AUDIO}")

    bert_path = PRETRAINED_DIR / "chinese-roberta-wwm-ext-large"
    if not bert_path.exists():
        raise FileNotFoundError(f"BERT 预训练模型不存在: {bert_path}")
    cnhubert_path = PRETRAINED_DIR / "chinese-hubert-base"
    if not cnhubert_path.exists():
        raise FileNotFoundError(f"cnHubert 预训练模型不存在: {cnhubert_path}")

    # 检测 GPU
    if torch.cuda.is_available():
        _device = "cuda"
        _is_half = True
        logging.info(f"  ✅ 检测到 GPU: {torch.cuda.get_device_name(0)}")
    else:
        _device = "cpu"
        _is_half = False
        logging.info("  ⚠️ 未检测到 GPU，使用 CPU 模式（速度会较慢）")

    # 加载推理函数（用我们精简版的 inference.py）
    t0 = time.time()
    try:
        # 把 gpt_sovits/ 加入路径（inference.py 在 gpt_sovits/ 下）
        sys.path.insert(0, str(GPT_SOVITS_DIR))
        from inference import get_tts_wav
        if PROFILE.refiner is not None:
            from inference import vq_model
            from aemeath_refiner import load_correction
            vq_model.aemeath_correction = load_correction(
                PROFILE.refiner, PROFILE.refiner_sha256, PROFILE.correction,
                next(vq_model.parameters()).device
            )
        if PROFILE.decoder is not None:
            from inference import vq_model
            from aemeath_decoder import apply_decoder
            apply_decoder(vq_model.dec, PROFILE)
        from tools.i18n.i18n import I18nAuto
        _tts_model = get_tts_wav
        _i18n = I18nAuto()
        logging.info(f"  ✅ 模型加载完成 ({time.time() - t0:.1f}s)")
    except Exception as e:
        logging.error(f"  ❌ 模型加载失败: {e}")
        traceback.print_exc()
        raise


@app.on_event("startup")
async def startup_event():
    init_model()


# ============== API 模型 ==============
class TTSRequest(BaseModel):
    text: str = Field(..., description="要合成的文本", max_length=1000)
    text_language: str = Field("zh", description="文本语言 (zh/en/ja)")
    ref_audio_path: Optional[str] = Field(None, description="参考音频路径（可选）")
    prompt_text: Optional[str] = Field(None, description="参考音频对应文本（可选）")
    prompt_language: str = Field("zh", description="参考音频语言")
    stability: Optional[Literal["off", "light", "balanced", "strong"]] = Field(
        None, description="R3 系列中文音高稳定，省略时沿用模型默认设置"
    )
    vocoder: Literal["original", "bigvgan"] = Field(
        "original", description="原始波形或本机 BigVGAN 重建，仅限 R3 系列中文"
    )
    delivery: str = Field("default", max_length=24, description="中文语气，选项见 /health 的 deliveries")
    drafts: int = Field(1, ge=1, le=4, description="每段候选数，2 至 4 需已安装校对模型的 R3 系列中文服务")
    seed: int = Field(-1, ge=-1, le=4294967295, description="随机种子，-1 表示随机")
    top_k: int = Field(PROFILE.top_k, ge=-1, description="Top-K 采样（-1 禁用）")
    top_p: float = Field(PROFILE.top_p, ge=0, le=1, description="Nucleus 采样阈值")
    temperature: float = Field(PROFILE.temperature, ge=0, le=2, description="采样温度")


# ============== 端点 ==============
@app.get("/")
async def root():
    """默认路由：返回 Web 控制台（HTML）

ROOT 解析策略：
  - 打包模式（EXE）：_internal/AV/api/inference_api.py → ROOT = _internal/AV/
    → web/ 在 ROOT/web/（PyInstaller 已复制）
  - 源码模式：AemeathVoice_Portable/api/inference_api.py → ROOT = AemeathVoice_Portable/
    → web/ 在仓库根 AemeathVoice/web/，需多找一层父目录
"""
    candidates = [ROOT / "web" / "index.html"]
    if not candidates[0].exists():
        candidates.append(ROOT.parent / "web" / "index.html")  # 仓库根的 web/
    for web_index in candidates:
        if web_index.exists():
            from fastapi.responses import HTMLResponse
            return HTMLResponse(content=web_index.read_text(encoding="utf-8"))
    return {
        "name": "Aemeath Voice API",
        "version": app.version,
        "device": _device,
        "is_half": _is_half,
        "endpoints": ["/", "/health", "/voices", "/tts"],
    }


@app.get("/health")
async def health():
    from aemeath_vocoder import available as has_vocoder
    vocoder = PROFILE.r3_family and has_vocoder(PRETRAINED_DIR)
    review = False
    if PROFILE.r3_family:
        from aemeath_review import available
        review = available()
    preference = os.environ.get("AEMEATH_WEB_DRAFTS", "1")
    stability = os.environ.get("AEMEATH_WEB_STABILITY", PROFILE.stability)
    if stability not in ("off", "light", "balanced", "strong"):
        stability = PROFILE.stability
    return {
        "status": "ok" if _tts_model is not None else "loading",
        "model": MODEL_NAME,
        "reference": REF_AUDIO.name,
        "is_half": _is_half,
        "version": PROFILE.version,
        "variant": PROFILE.variant,
        "acoustic_correction": PROFILE.refiner is not None,
        "decoder_update": PROFILE.decoder is not None,
        "bigvgan": vocoder,
        "web_vocoder": "bigvgan" if vocoder and os.environ.get("AEMEATH_WEB_VOCODER") == "bigvgan" else "original",
        "sampling": PROFILE.sampling,
        "review": review,
        "stability": PROFILE.stability,
        "deliveries": {k: v["label"] for k, v in PROFILE.deliveries.items()},
        "web_stability": stability if PROFILE.r3_family else None,
        "web_drafts": int(preference) if review and preference in ("2", "3", "4") else 1,
        "device": _device,
    }


@app.get("/voices")
async def list_voices():
    """列出可用参考音频"""
    ref_dir = MODELS_DIR / "reference"
    if not ref_dir.exists():
        return {"voices": []}
    voices = []
    for wav_path in sorted(ref_dir.glob("*.wav"), key=lambda p: (p.name != REF_AUDIO.name, p.name)):
        voices.append({"name": wav_path.name, "path": str(wav_path)})
    return {"voices": voices}


@app.post("/tts")
async def tts(req: TTSRequest):
    """文本转语音 → 返回 WAV 音频流"""
    if _tts_model is None:
        raise HTTPException(503, "模型尚未加载完成")

    # 默认参考音频
    ref_audio = req.ref_audio_path or str(REF_AUDIO)
    if not Path(ref_audio).is_absolute():
        ref_audio = str(MODELS_DIR / "reference" / ref_audio)
    if not Path(ref_audio).exists():
        raise HTTPException(404, f"参考音频不存在: {ref_audio}")

    known_prompts = {
        "story_153.wav": "你就是太严肃想太多啦，才老是沉着脸。",
        "basic_121029.wav": "和坏人讲不通道理的时候，就得火力压制嘛。所以，最近我在研究新的光炮射击阵列。",
        "basic_121068.wav": "世界由我守护。目标揭露",
    }
    if Path(ref_audio).name not in known_prompts:
        for key in (("r31", "r3") if PROFILE.variant in ("r31", "r32", "r33") else ("r3",)):
            info = r3_info(MODELS_DIR, key)
            if info:
                known_prompts.setdefault(info["reference"], info["transcript"])
            if Path(ref_audio).name in known_prompts:
                break
    prompt_text = req.prompt_text or known_prompts.get(Path(ref_audio).name)
    if not prompt_text:
        raise HTTPException(422, "使用自定义参考音频时请提供对应的 prompt_text")

    if not any(ch.isalnum() for ch in req.text):
        raise HTTPException(422, "请输入要朗读的文字")

    lang_map = {"zh": "中文", "en": "英文", "ja": "日文"}
    text_lang = _i18n(lang_map.get(req.text_language, "中文"))
    prompt_lang = _i18n(lang_map.get(req.prompt_language, "中文"))

    try:
        t0 = time.time()
        # 字符数 → 期望最长音频秒数。中文 0.25s/字（朗读节奏），最低 3s 上限 20s。
        text_len = len(req.text.strip())
        expect_max_sec = max(3.0, min(20.0, text_len * 0.25))
        # 硬上限：字符数 × 1.5（远超正常朗读速度，绝对是失控）
        hard_cap_sec = max(6.0, text_len * 1.5)
        seed = req.seed if req.seed >= 0 else secrets.randbelow(2 ** 32)
        audit = []
        delivery_status = {}
        selected_delivery = PROFILE.delivery(
            req.delivery, req.text_language,
            bool(req.ref_audio_path or req.prompt_text or req.prompt_language != "zh")
        )
        if req.vocoder == "bigvgan":
            from aemeath_vocoder import available as has_vocoder, rebuild
            if not PROFILE.r3_family or req.text_language != "zh":
                raise HTTPException(422, "BigVGAN 目前只支持 R3 系列中文")
            if not has_vocoder(PRETRAINED_DIR):
                raise HTTPException(422, "请先运行 scripts/prepare_vocoder.py --download 安装声码器")
        stability = req.stability
        if stability is None:
            stability = PROFILE.stability if req.text_language == "zh" else "off"
        if stability != "off" and (not PROFILE.r3_family or req.text_language != "zh"):
            raise HTTPException(422, "音高稳定仅支持 R3 系列中文")
        if req.drafts > 1 and (not PROFILE.r3_family or req.text_language != "zh"):
            raise HTTPException(422, "择优模式目前只支持 R3 系列中文")
        result = list(_tts_model(
            ref_wav_path=ref_audio,
            prompt_text=prompt_text,
            prompt_language=prompt_lang,
            text=req.text,
            text_language=text_lang,
            top_k=req.top_k,
            top_p=req.top_p,
            temperature=req.temperature,
            seed=seed,
            **({"stability": stability} if PROFILE.r3_family else {}),
            **({"delivery": selected_delivery, "delivery_status": delivery_status} if selected_delivery else {}),
            **({"drafts": req.drafts, "audit": audit} if req.drafts > 1 else {}),
        ))
        if not result:
            raise HTTPException(500, "合成失败：返回结果为空")

        sr, audio = result[-1]
        if req.vocoder == "bigvgan":
            audio = rebuild(audio, sr, PRETRAINED_DIR, _device)
        # 失控硬截断：输出 > 硬上限 → 截断音频（保留到硬上限对应位置）
        if not PROFILE.r3_family and audio is not None and sr:
            dur = len(audio) / sr
            if dur > hard_cap_sec:
                cap_samples = int(hard_cap_sec * sr)
                logging.warning(
                    f"[API] 输出 {dur:.1f}s 触发硬截断（hard_cap={hard_cap_sec:.1f}s），"
                    f"疑似 GPT EOS 学习不到位，截掉尾部 {dur-hard_cap_sec:.1f}s 模糊音"
                )
                audio = audio[:cap_samples]
        import soundfile as sf
        import numpy as np
        # soundfile 不支持 float16，转 float32
        if isinstance(audio, np.ndarray) and audio.dtype == np.float16:
            audio = audio.astype(np.float32)
        buf = io.BytesIO()
        sf.write(buf, audio, sr, format="WAV")
        buf.seek(0)

        duration = len(audio) / sr
        latency = time.time() - t0
        logging.info(f"  ✓ 合成: \"{req.text[:30]}...\" ({duration:.1f}s, {latency:.1f}s)")

        return StreamingResponse(
            buf,
            media_type="audio/wav",
            headers={
                "X-Duration": f"{duration:.2f}",
                "X-Seed": str(seed),
                "X-Drafts": str(req.drafts),
                "X-Stability": stability,
                "X-Vocoder": req.vocoder,
                "X-Decoder-Update": "1" if PROFILE.decoder is not None else "0",
                "X-Acoustic-Correction": "1" if PROFILE.refiner is not None and stability != "off" else "0",
                "X-Delivery": "default" if delivery_status.get("fallback") else req.delivery,
                "X-Delivery-Fallback": "1" if delivery_status.get("fallback") else "0",
                **({
                    "X-Selected-Drafts": ",".join(str(q["draft"]) for q in audit),
                    "X-Readback-Edits": str(sum(q["edits"] for q in audit)),
                } if audit else {}),
                "X-Latency": f"{latency:.2f}",
                "Content-Disposition": f'attachment; filename="aemeath_{int(time.time())}.wav"',
            },
        )
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"合成失败: {e}")


# ============== 入口 ==============
def main():
    parser = argparse.ArgumentParser(description="Aemeath Voice API 服务")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=9880, help="监听端口")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        import uvicorn
    except ImportError:
        print("❌ 缺少依赖: fastapi / uvicorn")
        print("请运行: pip install fastapi uvicorn[standard]")
        sys.exit(1)

    print(f"🚀 Aemeath Voice API 服务启动...")
    print(f"📡 监听地址: http://{args.host}:{args.port}")
    print(f"📖 API 文档: http://{args.host}:{args.port}/docs")
    print(f"📂 ROOT: {ROOT}")
    print()

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="warning",  # 减少 uvicorn 的日志噪音
        access_log=False,
    )


if __name__ == "__main__":
    main()