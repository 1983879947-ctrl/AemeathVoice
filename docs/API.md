# HTTP API

[安装](INSTALLATION.md)完成后，在仓库根目录运行 `.\.venv\Scripts\python.exe scripts/launch_aemeath_api.py`。默认仅监听 `127.0.0.1:9880`。完整安装后默认加载 R3.1。可加 `--r33` 试用 [R3.3](R33.md)，`--r32` 试用 [R3.2](R32.md)，`--r31` 明确指定 R3.1，`--r3` 明确指定 R3，`--r2` 选择 R2 或 `--original` 选择 E20，或加 `--port 9881` 修改端口。服务没有鉴权，建议仅在本机使用。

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

R3.1 在 CUDA 上就绪时的 `/health` 示例，`version` 表示 GPT-SoVITS 版本。

```json
{
  "status": "ok",
  "model": "aemeath-r31-s1e6-mx3",
  "reference": "story_301.wav",
  "is_half": true,
  "version": "v2Pro",
  "variant": "r31",
  "sampling": {"top_k": 20, "top_p": 0.74, "temperature": 0.74},
  "review": false,
  "web_drafts": 1,
  "stability": "strong",
  "web_stability": "strong",
  "deliveries": {"calm": "平静", "bright": "轻快"},
  "device": "cuda"
}
```

## 合成参数

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `text` | 必填 | 待合成文字，接口最多接收 1000 个字符。R3 系列中文超过 38 个字符时自动分段，每段语义生成上限约 24 秒 |
| `text_language` | `zh` | 本轮只验证了中文 |
| `ref_audio_path` | 当前模型的参考录音 | 可填 `/voices` 列出的文件名或服务端本地绝对路径 |
| `prompt_text` | 自动匹配内置录音 | 自定义参考录音请填写对应逐字稿 |
| `prompt_language` | `zh` | 参考录音语言 |
| `seed` | `-1` | 随机生成。也可指定 0 至 4294967295 的整数用于同机重复生成 |
| `vocoder` | `"original"` | R3 系列中文可选 `"bigvgan"`，需要预先安装声码器 |
| `delivery` | `"default"` | R3.3、R3.2 和 R3.1 中文使用默认参考时支持 `"calm"` 平静、`"bright"` 轻快 |
| `stability` | `"strong"` | R3 系列中文可选 `"off"`、`"light"`、`"balanced"` 或 `"strong"`。省略时沿用模型默认设置 |
| `drafts` | `1` | 1 至 4。大于 1 时需要 R3 系列中文服务和[本地校对模型](REVIEW.md) |
| `top_k` | `20` | 采样候选数 |
| `top_p` | `0.74` | 累计概率阈值 |
| `temperature` | `0.74` | 采样温度 |

表中默认值以 R3.1 为准。R3 只支持默认语气，音高稳定默认为 `"off"`。R2 和 E20 的默认值见 `/health` 的 `sampling`。R3 系列的 `is_half` 指语义侧配置，声学解码使用单精度。若自动重试，重放时传入响应头中的起始种子即可复现同一套重试逻辑。

默认仅传 `text` 即可。指定 `"ref_audio_path": "basic_121029.wav"` 只会换参考录音，切换权重需重启服务。响应头 `X-Seed` 记录起始随机种子，`X-Duration` 和 `X-Latency` 分别记录音频时长和合成耗时，单位均为秒。

`/health` 的 `deliveries` 列出额外可选语气。示例请求体为 `{"text":"今天想和你分享一个小秘密。","delivery":"calm","seed":17}`。`X-Delivery` 为实际语气。预设连续生成异常时，服务会从原始种子改用默认语气重新合成整条请求，`X-Delivery-Fallback` 为 `1`，其余成功请求为 `0`。自定义参考或非中文合成请使用 `default`。[听三种语气](R31_DELIVERY.md)。

R3.3 的 `/health` 中 `decoder_update` 为 `true`，成功返回音频时 `X-Decoder-Update` 为 `1`。关闭稳音仍保留解码器增量。

R3.3 和 R3.2 的 `/health` 中 `acoustic_correction` 为 `true`。成功请求响应头 `X-Acoustic-Correction` 为 `1` 时使用了自适应稳音，`stability` 设为 `off` 会同时关闭两级稳音。`/health` 中 `bigvgan` 表示本机可用性，`web_vocoder` 是网页初始值。API 省略 `vocoder` 时使用原始波形，响应头 `X-Vocoder` 返回实际选择。未安装时指定 `"bigvgan"` 会返回 422。可用 `{"text":"我们回去吧。","seed":17,"vocoder":"bigvgan"}` 测试。

`X-Stability` 返回实际使用的音高稳定档位。`/health` 中的 `stability` 是模型默认值，`web_stability` 是网页初始值。旧版模型的 `web_stability` 为 `null`。非中文请求和旧模型仅支持关闭。示例请求体为 `{"text":"今天的风很温柔。","seed":17,"stability":"balanced"}`。详见[同种子对比](STABILITY.md)。

多次择优的响应头还会给出 `X-Selected-Drafts` 和 `X-Readback-Edits`，前者为各段选中的序号，后者是识别出的音节差异总数。`review` 表示找到了校对资源，首次择优会正式校验文件。`web_drafts` 只影响网页初始值。

找不到参考录音会返回 404，缺失自定义录音的逐字稿或参数越界会返回 422。模型未就绪时返回 503。推理失败时返回 500，可查看服务窗口的报错。
