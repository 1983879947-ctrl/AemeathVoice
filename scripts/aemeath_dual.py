"""使用本机 CosyVoice 3 朗读，再由爱弥斯 R3.1 声学模型合成，输出 32 kHz WAV。"""

import argparse
from datetime import datetime
import os
from pathlib import Path
import secrets
import sys
import time

from dual.resources import DEFAULT_CACHE

ROOT = Path(__file__).resolve().parents[1]


def parameters():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="中文台词")
    group.add_argument(
        "--interactive", action="store_true", help="只加载一次模型，逐行输入台词"
    )
    parser.add_argument(
        "--cache", type=Path, default=DEFAULT_CACHE, help="双模型额外资源的位置"
    )
    parser.add_argument(
        "--reading",
        choices=["153", "301", "short"],
        default="153",
        help="选择朗读参考，short 只保留剧情 153 前半句",
    )
    parser.add_argument(
        "--r32", action="store_true", help="加用 R3.2 的自适应稳音，稳音设为 off 时跳过"
    )
    parser.add_argument(
        "--vocoder",
        choices=["original", "bigvgan"],
        default="original",
        help="可选本机 BigVGAN 波形重建",
    )
    parser.add_argument("--output", type=Path, help="单条输出的 WAV 路径")
    parser.add_argument(
        "--folder", type=Path, default=ROOT / "aemeath_outputs", help="默认输出文件夹"
    )
    parser.add_argument("--seed", type=int, default=-1, help="起始随机种子，默认随机")
    parser.add_argument(
        "--stability", choices=["strong", "balanced", "light", "off"], default="strong"
    )
    parser.add_argument(
        "--no-graph", action="store_true", help="使用普通逐步解码，可能改变随机结果"
    )
    args = parser.parse_args()
    if not -1 <= args.seed < 2**32:
        parser.error("--seed 应为 -1 至 4294967295 的整数")
    if args.text is not None and not args.text.strip():
        parser.error("请输入要合成的中文")
    if args.output is not None:
        if args.interactive or args.output.suffix.lower() != ".wav":
            parser.error("--output 只适用于单句合成，文件名以 .wav 结尾")
        if args.output.exists():
            parser.error("已存在同名文件，请更换输出路径")
    return args


def speak(engine, text, args):
    import soundfile as sf

    seed = secrets.randbelow(2**32) if args.seed == -1 else args.seed
    start = time.monotonic()
    wav, actual = engine.say(
        text,
        seed,
        stability=args.stability,
        reading=args.reading,
        adaptive=args.r32,
        vocoder=args.vocoder,
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dst = (
        (args.output or (args.folder / f"dual_{stamp}_{seed}.wav"))
        .expanduser()
        .resolve()
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("xb") as f:
        sf.write(f, wav, 32000, format="WAV", subtype="PCM_16")
    print(
        f"生成 {len(wav) / 32000:.2f} 秒，耗时 {time.monotonic() - start:.2f} 秒，种子 {seed}，各段实际种子 {actual}"
    )
    print(dst, flush=True)


def main():
    args = parameters()
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        USE_TF="0",
    )
    print("正在校验并加载本机朗读模型和爱弥斯声学权重…", flush=True)
    from dual.voice import DualVoice

    engine = DualVoice(
        ROOT,
        args.cache.expanduser().resolve(),
        ROOT / "models/dual",
        accelerated=not args.no_graph,
    )
    if not args.interactive:
        speak(engine, args.text, args)
        return
    print("每行一条中文台词，直接按回车退出。", flush=True)
    while True:
        try:
            line = input("台词 > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            break
        try:
            speak(engine, line, args)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
        except RuntimeError as exc:
            from aemeath_quality import InvalidPrediction

            if not isinstance(exc, InvalidPrediction):
                raise
            print(str(exc), file=sys.stderr)


if __name__ == "__main__":
    main()
