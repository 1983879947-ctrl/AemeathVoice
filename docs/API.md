# HTTP API

[安装](INSTALLATION.md)完成后，在仓库根目录运行 `.\.venv\Scripts\python.exe scripts/launch_aemeath_api.py`。默认仅监听 `127.0.0.1:9880`。可加 `--r2` 选择 R2 或 `--original` 选择 E20，或加 `--port 9881` 修改端口。服务没有鉴权，建议仅在本机使用。

## 生成一段中文语音

在另一窗口中用 PowerShell 调用。下例显式发送 UTF-8，避免旧版 PowerShell 把中文转成问号。

```powershell
$body = @{ text = '你好，我是爱弥斯。今天想和你分享一个小秘密。' } | ConvertTo-Json
Invoke-RestMethod -Uri 'http://127.0.0.1:9880/tts' -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body)) -OutFile 'aemeath.wav'
```

Python 示例只用标准库。

```python
import json
from pathlib import Path
from urllib.request import Request, urlopen

base = "http://127.0.0.1:9880"
with urlopen(base + "/health") as response:
    print(json.load(response))

payload = {"text": "等雨停了，我想再去看看那片开满鲜花的山坡。"}
request = Request(
    base + "/tts",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urlopen(request, timeout=120) as response:
    Path("aemeath.wav").write_bytes(response.read())
```

## 服务端点

| 请求 | 作用 |
| --- | --- |
| `GET /` | 浏览器控制台 |
| `GET /health` | 服务状态、当前模型、默认参考录音、设备及半精度状态 |
| `GET /voices` | 服务器参考录音目录中的 WAV 清单，默认参考排在首位 |
| `POST /tts` | 接收 JSON，成功时返回 `audio/wav`，32 kHz 单声道 |
| `GET /docs` | 交互式接口文档 |

R2 在 CUDA 上就绪时的 `/health` 示例，`version` 表示 GPT-SoVITS 版本。

```json
{
  "status": "ok",
  "model": "aemeath-r2-s1e4-s2e8",
  "reference": "story_153.wav",
  "is_half": true,
  "version": "v2",
  "variant": "r2",
  "sampling": {"top_k": 20, "top_p": 0.6, "temperature": 0.6},
  "device": "cuda"
}
```

## 合成参数

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `text` | 必填 | 待合成文字，接口最多接收 1000 个字符。单次生成约 24 秒封顶，长文需自行分句 |
| `text_language` | `zh` | 本轮只验证了中文 |
| `ref_audio_path` | 当前模型的参考录音 | 可填 `/voices` 列出的文件名或服务端本地绝对路径 |
| `prompt_text` | 自动匹配内置录音 | 自定义参考录音请填写对应逐字稿 |
| `prompt_language` | `zh` | 参考录音语言 |
| `seed` | `-1` | 随机生成。也可指定 0 至 4294967295 的整数用于同机重复生成 |
| `top_k` | `20` | 采样候选数 |
| `top_p` | `0.6` | 累计概率阈值 |
| `temperature` | `0.6` | 采样温度 |

默认仅传 `text` 即可。指定 `"ref_audio_path": "basic_121029.wav"` 只会换参考录音，切换权重需重启服务。响应头 `X-Seed` 记录起始随机种子，`X-Duration` 和 `X-Latency` 分别记录音频时长和合成耗时，单位均为秒。

找不到参考录音会返回 404，缺失自定义录音的逐字稿或参数越界会返回 422。模型未就绪时返回 503。推理失败时返回 500，可查看服务窗口的报错。
