# 双模型朗读试用版

[同句试听 42.24 秒](../examples/dual_reading.wav) · [离线盲听](LISTEN.md) · [朗读参考对照](ALTERNATIVE.md) · [声学转换实验](BRIDGE.md)

遇到计数、重复字或句尾漏读时，可以用这套独立的中文朗读入口重试。第一步用 CosyVoice 3 决定节奏、停顿和发音，第二步用中文 HuBERT 提取语义，再用爱弥斯 MX3 解码器合成。声学模型沿用 R3.1，也能加用 R3.2 的自适应稳音。输出为 32 kHz 单声道 PCM16 WAV。

入口是独立的命令行。默认网页和 API 继续使用 GPT-SoVITS。双模型首次加载较慢，适合一次启动后连续输入多句。需要支持 bfloat16 的 NVIDIA 显卡。本机测试环境为 Windows、Python 3.11、PyTorch 2.11、12 GB 显存。建议先关闭其他占用显存的本地语音服务。

## 第一次使用

先完成[常规安装](INSTALLATION.md)，核对 R3.1 声学模型、中文 HuBERT 和仓库中的剧情 301、153 参考音。在仓库根目录、同一个 Python 环境运行以下命令。

```powershell
python -m pip install -r requirements-dual.txt
python scripts/dual/resources.py --download
python scripts/dual/resources.py
python scripts/aemeath_dual.py --interactive
```

第二步按[固定清单](../scripts/dual/assets.json)获取 38 个文件，共约 3.44 GB。来源包含 [Fun-CosyVoice3](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512/tree/29e01c4e8d000f4bcd70751be16fa94bf3d85a18)、CosyVoice 和 Matcha 的代码及许可证。下载程序会核对文件大小和 SHA-256。网络中断后可重跑同一命令。省略 `--download` 只检查本机缓存。合成全程在本机进行。

默认缓存目录为用户主目录下的 `.cache/aemeath/dual`。需要其他位置时，在下载、校验和朗读命令中都加上相同的 `--cache 目录`，也可以设置 `AEMEATH_DUAL_CACHE`。自带的两段参考特征由仓库已公开的参考音生成。资源缓存、原始训练集和训练过程文件不随仓库分发。

## 生成语音

首次配置好后，双击 `start_dual.bat`。等待提示后每行输入一条中文台词，空行退出。默认保存到 `aemeath_outputs`。每次打印实际文件名和使用的种子。下例适合只生成一个文件，目标文件已经存在时会停止，避免覆盖。

```powershell
python scripts/aemeath_dual.py --text "一、二、三、四，刚好够我们分。" --seed 42 --output count.wav
python scripts/aemeath_dual.py --text "一、二、三、四，刚好够我们分。" --reading short --seed 42 --output quick.wav
python scripts/aemeath_dual.py --interactive --r32
```

- `--reading 153` 默认使用完整剧情 153。`short` 只用它的前半句。`301` 使用原来的剧情 301。声学参考始终保留剧情 301。换提示会影响读音、停顿和语调。
- `--stability` 可选 `strong`、`balanced`、`light` 或 `off`。默认较强。`--r32` 额外启用 [SG2](R32.md)。关闭稳音时一并跳过 SG2。
- `--vocoder bigvgan` 在生成后重建波形，需要先[安装声码器](R32.md#可选的-bigvgan)。它增加耗时和显存占用，中间采样率为 24 kHz。
- 省略 `--seed` 时随机采样。长段落会拆成短句。过短、过长或持续重复的语义序列会自动重试，控制台列出各段最终使用的种子。这项检查无法识别所有错读。
- `--no-graph` 适用于显卡无法使用 CUDA Graph 的情况，输出可能变化。请用中文自然表达，特殊控制标签会被拒绝。数字、日期和多音字建议按希望读出的方式输入。

## 试听位置

每句使用种子 42，响度匹配。三组分别为 R3.1、双模型完整 153 和双模型短参考。双模型使用默认较强稳音和原始声码器，不额外启用 SG2。

| 台词 | R3.1 | 完整参考 | 短参考 |
| --- | ---: | ---: | ---: |
| 一、二、三、四，刚好够我们分。 | 0.00 | 6.23 | 9.78 |
| 等等，我差点把最重要的东西落下了。 | 12.58 | 16.21 | 20.36 |
| 不急，我们还有很多很多时间。 | 24.84 | 27.95 | 31.66 |
| 当心台阶，慢一点。 | 34.82 | 37.21 | 40.12 |

第一句可以听到计数快慢和换气位置的明显差异。第三句完整提示仍会在句首带出气声。第四句短提示的“当”听起来不够准确。这些片段用于比较，也保留了失败情况。

## 首轮测量

沿用 40 句话和种子 17、42，共 80 段。以下是最终 32 kHz 输出，每组目标 1,034 个音节，转写由 SenseVoice 计算，忽略声调。句首候选指[独立低能量气声](ALTERNATIVE.md)的候选段数，清辅音和弱读也可能触发。

| 方式 | 句首候选 | 起音中位数，秒 | SenseVoice 差异 | 剧情 CAM++ | 独立对白 CAM++ | UTMOS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 完整 153 | 15 | .36 | 17 | .827 | .775 | 2.875 |
| 完整 153 加 SG2 | 15 | .36 | 20 | .828 | .772 | 2.863 |
| 短参考 | 7 | .52 | 14 | .823 | .773 | 2.939 |

短参考在这批数据里候选气声更少，但起音时间中位数更长。它也发生了特定首字错音，所以保留两种提示供复听。以上实验按首轮固定种子直接生成，交互入口在检测到异常时会换种子。

本项目为非官方语音实验，请在有权使用的范围内使用并清楚标注合成语音。
