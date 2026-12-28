"""Verify the model files without importing torch or loading checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="核对角色权重和默认参考录音的 SHA-256")
    parser.add_argument("--profile", choices=["r2", "original", "all"], default="all")
    profile = parser.parse_args().profile
    manifest = json.loads((ROOT / "models/MANIFEST.json").read_text(encoding="utf-8"))
    files = {item["path"]: item for item in manifest["files"]}
    errors = []
    for name, paths in manifest["profiles"].items():
        if profile not in ("all", name):
            continue
        for path in paths.values():
            file = ROOT / path
            if not file.is_file():
                errors.append(f"缺少 {path}")
                continue
            if file.stat().st_size != files[path]["size_bytes"]:
                errors.append(f"大小不符 {path}")
                continue
            with file.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != files[path]["sha256"]:
                errors.append(f"SHA-256 不符 {path}")
            else:
                print(f"OK  {path}")
    if errors:
        raise SystemExit("\n".join(errors + ["请确认已执行 git lfs pull，并检查本地文件是否改动。"]))


if __name__ == "__main__":
    main()
