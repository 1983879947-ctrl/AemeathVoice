"""Start the local web console and HTTP API using the packaged inference code."""
import argparse
import json
import os
from pathlib import Path
import sys
import threading
import time
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parents[1]


def open_when_ready(port):
    url = f"http://127.0.0.1:{port}"
    for _ in range(180):
        try:
            with urlopen(url + "/health", timeout=2) as response:
                if json.load(response).get("status") == "ok":
                    webbrowser.open(url)
                    return
        except (OSError, ValueError):
            pass
        time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description="爱弥斯本地语音服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9880)
    parser.add_argument("--reload", action="store_true")
    voice = parser.add_mutually_exclusive_group()
    voice.add_argument("--r2", action="store_true", help="选择旧版 R2")
    voice.add_argument("--r33", action="store_true", help="选择 R3.3，启用微调的 32 kHz 波形解码器")
    voice.add_argument("--r32", action="store_true", help="选择 R3.2，中文语音使用自适应稳音网络")
    voice.add_argument("--r31", action="store_true", help="选择 R3.1")
    voice.add_argument("--r3", action="store_true", help="选择 R3")
    voice.add_argument("--original", action="store_true", help="选择 E20 和纯对白参考")
    parser.add_argument("--open", action="store_true", help="加载完成后打开浏览器")
    args = parser.parse_args()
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
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    sys.path[:0] = [str(ROOT / "api"), str(ROOT / "AemeathVoice_Portable")]
    import uvicorn

    print(f"http://{args.host}:{args.port}", flush=True)
    if args.open and args.host in ("127.0.0.1", "localhost"):
        threading.Thread(target=open_when_ready, args=(args.port,), daemon=True).start()
    uvicorn.run("inference_api:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
