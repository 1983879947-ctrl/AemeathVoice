"""Opt-in model installation for local Mandarin readback and speaker matching."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import Request, urlopen


PACKAGE = Path(__file__).resolve().parents[1] / "AemeathVoice_Portable"
sys.path.insert(0, str(PACKAGE / "gpt_sovits"))
from aemeath_readback import WEIGHTS, check_files
from aemeath_review import directory

SENSE = (
    "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/"
    "resolve/2365baeacb507f821a0c8120fcee3d484dba7a07/"
)
CAMP = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
    "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
)
URLS = {"model.int8.onnx": SENSE + "model.int8.onnx", "tokens.txt": SENSE + "tokens.txt", "camp.onnx": CAMP}


def valid(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected


def install(name, folder, source):
    dest = folder / name
    digest = WEIGHTS[name]
    if valid(dest, digest):
        print("已校验", name)
        return
    if dest.exists():
        raise ValueError(f"{dest} 的校验值不符，保留现有文件，请先另存或移走")
    folder.mkdir(exist_ok=True, parents=True)
    path = None
    try:
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as f:
            path = Path(f.name)
            if source:
                print("本地导入", name, flush=True)
                with (source / name).open("rb") as src:
                    shutil.copyfileobj(src, f)
            else:
                print("下载", name, flush=True)
                request = Request(URLS[name], headers={"User-Agent": "AemeathVoice-Setup/1.2"})
                with urlopen(request, timeout=150) as src:
                    shutil.copyfileobj(src, f, 1 << 20)
        if not valid(path, digest):
            raise ValueError(f"{name} 校验失败，未安装")
        if dest.exists():
            raise ValueError(f"检测到并行安装，请重新校验 {name}")
        os.replace(path, dest)
    finally:
        if path:
            path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="安装额外的离线校对模型，约 268 MB。请先阅读 docs/REVIEW.md。")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="仅离线检查现有文件，不下载")
    mode.add_argument("--from-dir", type=Path, help="从已有的三个模型文件导入，不连接网络")
    args = parser.parse_args()
    folder = directory()
    try:
        if not args.check:
            for name in WEIGHTS:
                install(name, folder, args.from_dir)
        check_files(folder)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("本地校对已就绪", folder)


if __name__ == "__main__":
    main()
