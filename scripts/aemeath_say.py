"""单句合成。直接使用仓库中的推理代码，无需先启动 HTTP 服务。"""
import argparse
from datetime import datetime
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True)
    parser.add_argument("--lang", default="zh", choices=["zh", "en", "ja"])
    parser.add_argument("--ref-audio", help="参考文件名或本地路径")
    parser.add_argument("--ref-text", help="参考录音的逐字文本")
    parser.add_argument("--output", type=Path)
    voice = parser.add_mutually_exclusive_group()
    voice.add_argument("--r2", action="store_true", help="选择旧版 R2")
    voice.add_argument("--r33", action="store_true", help="选择 R3.3，启用微调的 32 kHz 波形解码器")
    voice.add_argument("--r32", action="store_true", help="选择 R3.2，中文语音使用自适应稳音网络")
    voice.add_argument("--r31", action="store_true", help="选择 R3.1")
    voice.add_argument("--r3", action="store_true", help="选择 R3")
    voice.add_argument("--original", action="store_true", help="选择 E20")
    parser.add_argument("--seed", type=int, default=-1, help="固定随机种子，-1 表示随机")
    parser.add_argument("--delivery", default="default", help="中文语气预设，默认使用模型原有语气")
    parser.add_argument("--vocoder", default="original", choices=["original", "bigvgan"],
                        help="使用原始波形，或用本机 BigVGAN 重新生成波形")
    parser.add_argument("--stability", choices=["off", "light", "balanced", "strong"],
                        help="R3 系列中文音高稳定，可关闭或选择轻微、适中、较强")
    parser.add_argument("--drafts", type=int, choices=(1, 2, 3, 4), default=1,
                        help="R3 系列中文每段合成次数。多次择优需安装本地校对模型")
    args = parser.parse_args()
    if not -1 <= args.seed < 2 ** 32:
        parser.error("--seed 需为 -1 至 4294967295 的整数")
    if not args.text.strip():
        parser.error("--text 不能为空")
    if args.original:
        os.environ["AEMEATH_VARIANT"] = "original"
    elif args.r33:
        os.environ["AEMEATH_VARIANT"] = "r33"
    elif args.r32:
        os.environ["AEMEATH_VARIANT"] = "r32"
    elif args.r31:
        os.environ["AEMEATH_VARIANT"] = "r31"
    elif args.r2 or args.r3:
        os.environ["AEMEATH_VARIANT"] = "r2" if args.r2 else "r3"
    output = args.output or ROOT / "aemeath_outputs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f.wav")
    output = output.resolve()
    ref = args.ref_audio
    if ref and Path(ref).is_file():
        ref = str(Path(ref).resolve())

    sys.path[:0] = [str(ROOT / "api"), str(ROOT / "AemeathVoice_Portable")]
    import inference_api as api
    import soundfile as sf

    reference, transcript = api.resolve_reference(ref, args.ref_text)
    if args.drafts > 1 and (not api.PROFILE.r3_family or args.lang != "zh"):
        parser.error("择优模式目前只支持 R3 系列中文")
    if args.stability not in (None, "off") and (not api.PROFILE.r3_family or args.lang != "zh"):
        parser.error("音高稳定仅支持 R3 系列中文")
    try:
        delivery = api.PROFILE.delivery(args.delivery, args.lang, bool(ref or args.ref_text))
    except ValueError as exc:
        parser.error(str(exc))
    if args.vocoder == "bigvgan":
        from aemeath_vocoder import available, rebuild
        if args.lang != "zh" or not api.PROFILE.r3_family:
            parser.error("BigVGAN 目前只支持 R3 系列中文")
        if not available(api.PRETRAINED_DIR):
            parser.error("请先运行 scripts/prepare_vocoder.py --download 安装声码器")
    audit = []
    delivery_status = {}
    api.init_model()
    language = api._i18n({"zh": "中文", "en": "英文", "ja": "日文"}[args.lang])
    sr, audio = list(api._tts_model(
        ref_wav_path=reference,
        prompt_text=transcript,
        prompt_language=api._i18n("中文"),
        text=args.text,
        text_language=language,
        seed=args.seed,
        drafts=args.drafts,
        stability=args.stability,
        delivery=delivery,
        delivery_status=delivery_status,
        audit=audit,
    ))[-1]
    if args.vocoder == "bigvgan":
        audio = rebuild(audio, sr, api.PRETRAINED_DIR, api._device)
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, audio.astype("float32", copy=False), sr, format="WAV")
    if delivery_status.get("fallback"):
        print("预设语气未通过完整性检查，已用同一种子和默认语气重新合成全文")
    if audit:
        print("各段选中的候选序号", [r["draft"] for r in audit])
        print("识别音节差异（仅供复听参考）", sum(r["edits"] for r in audit))
    print(output)


if __name__ == "__main__":
    main()
