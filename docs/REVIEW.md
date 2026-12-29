# R3.1 与 R3 中文择优

[听单次与三选一对比](../examples/r3_review.wav) · [逐句结果](r3-review.csv) · [R3 训练记录](R3.md)

单次合成是默认方式。装好可选模型后，能为每段中文生成 2 至 4 个版本，逐一核对字音，再结合声纹相似度、音高和周期变化选出一整段。不会把不同版本里的单字拼在一起。此功能适合愿意多等一些时间、又不想手动重复生成的场景。最终仍需复听。

## 准备可选模型

先完成[主程序安装](INSTALLATION.md)。择优需要 R3.1 或 R3 权重、[SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall) 的 [ONNX 版本](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17)和 [CAM++ 中文说话人模型](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models)。请先阅读上游模型卡和使用许可。仓库不分发这些通用模型。以下命令下载约 268 MB，逐个核对 SHA-256。

```powershell
.\.venv\Scripts\python.exe scripts/setup_review.py
.\.venv\Scripts\python.exe scripts/setup_review.py --check
```

模型保存在 `AemeathVoice_Portable/models/review/`。离线机器可将 `model.int8.onnx`、`tokens.txt`、`camp.onnx` 从已安装的机器复制到同一目录，也可执行 `scripts/setup_review.py --from-dir 本地目录` 导入。`--check` 和 `--from-dir` 均不会联网。推理不会自动下载模型，不会将音频或台词交给外部服务。选择单次合成无需安装或加载这组模型。

## 网页、命令行与 API

- 启动 R3.1 或 R3，选择中文。`/health` 显示 `review: true` 时，网页会出现“中文择优”。选“两次选一”“三次选一”或“四次选一”。合成时长相应增加。
- 终端执行以下命令，最终只保存被选中的 WAV。

```powershell
.\.venv\Scripts\python.exe scripts/aemeath_say.py --r31 --drafts 3 --seed 17 --text "好，好，好，我答应你。" --output chosen.wav
```

- `POST /tts` 可传 `{"text":"好，好，好，我答应你。","drafts":3,"seed":17}`。省略 `drafts` 等同于 1。仅 R3.1 和 R3 中文支持多次择优，缺少相应资源时返回 422。
- `X-Seed` 是起始种子，`X-Drafts` 是每段请求的候选数。多次择优还有 `X-Selected-Drafts` 和 `X-Readback-Edits`，依次表示每段选中的序号（从 1 开始）和识别出的音节差异总数。复现时保留模型、原文、起始种子、候选数与采样设置。
- 不同种子按段独立生成。每个候选都受长度和循环检查保护，拒绝的版本不会拼进最终输出。若全部失败，需缩短原句或改动停顿。
- 本机可设置 `AEMEATH_REVIEW_DIR` 选择其他校对模型目录。网页的初始候选数可用 `AEMEATH_WEB_DRAFTS` 设置为 1 至 4。此项不影响 API 的默认值。

## 对照结果与限制

开发集包含 24 句中文，涵盖极短语气词、重复词、数字、疑问和正常对白。起始种子为 17。A、B 分别生成 72 个候选，对比每句的第一个版本和三选一的结果。三选一使用 SenseVoice 的本地 CTC 结果、训练集音色中心和波形统计，Whisper 与 WeSpeaker 不参与选择。句子较短，不宣称普遍改善。

| 配置 | SenseVoice 音节差异 | Whisper 音节差异 | 短时音高残差，半音 | WeSpeaker 剧情组相似度 |
| --- | ---: | ---: | ---: | ---: |
| A，单次 | 8 | 8 | 0.539 | 0.810 |
| A，三选一 | 6 | 9 | 0.523 | 0.806 |
| B，单次 | 11 | 14 | 0.545 | 0.816 |
| B，三选一 | 8 | 12 | 0.587 | 0.818 |

表中 SenseVoice 逐条重新识别，对已经保存的 16 位 WAV 使用 sherpa-onnx。它与择优阶段的同一识别模型共享偏差。计数比较无声调的普通话音节，可能漏掉声调和同音错误。另一套识别器也可能将语气词省略。短时音高残差和声纹分数的定义见 [R3](R3.md)。A 和 B 的配置见[三版复测](R3.md#20-句新台词复测)。

[试听](../examples/r3_review.wav)中每句依次播放**单次合成、三选一**。保存原 WAV 的音量，只在中间插入静音。选了两处识别改善、两处独立识别器给出更多疑点的样本。

| 起点 | 模型 | 重点复听 |
| --- | --- | --- |
| 0.00 秒 | A | “好，好，好”有没有多读一个“好” |
| 8.93 秒 | B | “晚安，做个好梦”是否清楚 |
| 18.50 秒 | A | “看日出”的“看” |
| 26.91 秒 | A | “我想啊”的“啊” |

择优未核实专名和声调。发现疑点时，建议先试听原句和单次版本，再决定是否更换种子。脚本 `python scripts/check_review.py` 可以在不加载模型的情况下检查选择顺序、音节距离、失败处理和简单的音高测量。

[转写中的数字换算规则和修订记录](ASR_NUMBERS.md)
