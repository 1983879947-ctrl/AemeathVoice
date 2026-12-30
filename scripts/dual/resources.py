"""Install the pinned, optional reader in a separate cache, and verify it offline."""

import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

INDEX = Path(__file__).with_name("assets.json")
DEFAULT_CACHE = Path(
    os.environ.get("AEMEATH_DUAL_CACHE", Path.home() / ".cache" / "aemeath" / "dual")
)


def dependencies():
    assets = json.loads(INDEX.read_text("utf-8"))
    for name, record in assets.items():
        url = urlsplit(record["url"])
        if (
            "\\" in name
            or ":" in name
            or ".." in name.split("/")
            or not name.startswith(("code/", "cv3/"))
            or url.scheme != "https"
            or url.netloc not in ("raw.githubusercontent.com", "huggingface.co")
        ):
            raise ValueError(f"资源清单含无效路径 {name!r}")
    return assets


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def valid(path, record):
    return (
        path.is_file()
        and path.stat().st_size == record["bytes"]
        and checksum(path) == record["sha256"]
    )


def _get(file, record):
    part = file.with_name(file.name + ".partial")
    file.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        if valid(part, record):
            part.replace(file)
            return
        pos = part.stat().st_size if part.is_file() else 0
        if pos >= record["bytes"]:
            pos = 0
        headers = {"Accept-Encoding": "identity", "User-Agent": "Aemeath-Voice/dual"}
        if pos:
            headers["Range"] = f"bytes={pos}-"
        try:
            request = Request(record["url"], headers=headers)
            with urlopen(request, timeout=120) as response:
                if response.status == 206:
                    if not response.headers.get("Content-Range", "").startswith(
                        f"bytes {pos}-"
                    ):
                        raise OSError("无法确认续传位置")
                elif response.status == 200:
                    pos = 0
                else:
                    raise OSError("下载响应无效")
                with part.open("ab" if pos else "wb") as stream:
                    while block := response.read(1024 * 1024):
                        if stream.tell() + len(block) > record["bytes"]:
                            raise OSError("下载超过清单大小")
                        stream.write(block)
            if valid(part, record):
                part.replace(file)
                return
        except OSError:
            if attempt == 4:
                raise
        time.sleep(1 + attempt * 2)
    raise OSError(f"{file.name} 校验失败，已保留不完整下载供重试")


def prepare(cache, download=False):
    records = dependencies()
    missing = []
    for name, record in records.items():
        file = cache / name
        if not valid(file, record):
            if download:
                print(f"下载并校验 {name}  {record['bytes'] / 1e6:.2f} MB", flush=True)
                _get(file, record)
            else:
                missing.append(name)
    if missing:
        raise FileNotFoundError(
            f"双模型资源有 {len(missing)} 项缺失或校验失败，首项 {missing[0]}。"
            "请先按说明运行 resources.py --download"
        )
    return records


def _lean_module(path, source):
    # Load the same inference classes without the unrelated ASR tokenizer,
    # training utilities or their optional dependencies. The cache is unchanged.
    text = source.read_text(encoding="utf-8")
    if source.name == "tokenizer.py":
        text = (
            "from functools import lru_cache\nimport torch\nfrom transformers import AutoTokenizer\n"
            + text[text.index("class CosyVoice2Tokenizer(") :]
        )
    elif source.name == "flow_matching.py" and "matcha" in source.parts:
        text = text.split("class CFM(")[0]
        text = "\n".join(
            line
            for line in text.splitlines()
            if not line.startswith(
                (
                    "from matcha.models.components.decoder",
                    "from matcha.utils.pylogger",
                    "log = get_pylogger",
                )
            )
        )
        if "class BASECFM(" not in text:
            raise ValueError("缺少所需声学模块")
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


@contextmanager
def runtime(cache):
    """Use only the verified subset. Leave the cache, user settings and source files intact."""
    records = prepare(cache)
    with TemporaryDirectory(prefix="aemeath-dual-") as directory:
        root = Path(directory)
        for name in records:
            if not (
                name.startswith("code/") or name.startswith("cv3/CosyVoice-BlankEN/")
            ):
                continue
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if name in (
                "code/matcha/models/components/flow_matching.py",
                "code/cosyvoice/tokenizer/tokenizer.py",
            ):
                _lean_module(target, cache / name)
            else:
                shutil.copyfile(cache / name, target)
        for name in ("matcha", "matcha/models", "matcha/models/components"):
            (root / "code" / name / "__init__.py").touch()
        entry = str(root / "code")
        sys.path.insert(0, entry)
        importlib.invalidate_caches()
        try:
            yield root / "cv3/CosyVoice-BlankEN"
        finally:
            sys.path.remove(entry)


def main():
    p = argparse.ArgumentParser(
        description="安装或离线校验爱弥斯双模型朗读资源，默认只检查。"
    )
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument(
        "--download", action="store_true", help="下载缺失文件并修复未通过校验的缓存"
    )
    args = p.parse_args()
    records = prepare(args.cache.expanduser().resolve(), args.download)
    size = sum(a["bytes"] for a in records.values())
    print(f"校验通过，共 {len(records)} 项，{size / 1e9:.3f} GB")


if __name__ == "__main__":
    main()
