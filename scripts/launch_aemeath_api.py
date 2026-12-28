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
    parser.add_argument("--original", action="store_true", help="选择 E20 和纯对白参考")
    parser.add_argument("--open", action="store_true", help="加载完成后打开浏览器")
    args = parser.parse_args()
    if args.original:
        os.environ["AEMEATH_VARIANT"] = "original"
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
