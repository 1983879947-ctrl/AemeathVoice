"""Fetch only the two optional, publicly available BigVGAN assets."""

import argparse
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

PORTABLE = Path(__file__).resolve().parents[1] / "AemeathVoice_Portable"
sys.path.insert(0, str(PORTABLE / "gpt_sovits"))
from aemeath_vocoder import location, check, FILES, REVISION


def main():
    parser = argparse.ArgumentParser(
        description="核验本机 BigVGAN 或按需下载锁定版本的两个文件"
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="从 NVIDIA 的 Hugging Face 仓库下载约 450 MB",
    )
    args = parser.parse_args()
    dst = location(PORTABLE / "models/pretrained")
    try:
        check(dst)
    except (ValueError, FileNotFoundError) as exc:
        if not args.download:
            raise SystemExit(str(exc)) from exc
        from huggingface_hub import hf_hub_download

        dst.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=dst) as temp:
            stage = Path(temp)
            for name in FILES:
                file = hf_hub_download(
                    repo_id="nvidia/bigvgan_v2_24khz_100band_256x",
                    revision=REVISION,
                    filename=name,
                )
                shutil.copyfile(file, stage / name)
            check(stage)
            for name in FILES:
                (stage / name).replace(dst / name)
        check(dst)
    print("BigVGAN 校验通过", dst)


if __name__ == "__main__":
    main()
