# 爱弥斯语音 · Aemeath Voice

在本机合成《鸣潮》爱弥斯的中文语音。**默认使用 R3.1**，可选默认、平静和轻快三种语气。支持网页、命令行和 HTTP 接口，输出 32 kHz WAV。

[听 R3.1 五句](examples/aemeath_r31.wav) · [比较三种语气](docs/R31_DELIVERY.md) · [听新旧同句对比](examples/r31_holdout.wav) · [Windows 安装](docs/INSTALLATION.md) · [更新日志](CHANGELOG.md)

## 先听哪一段

- **五句成品**共 22.79 秒，固定种子 83。先听问候与问句，10.84 秒起是长句，19.07 秒起是“嗯，能和你一起回家，真好”。只在句间插入静音。
- **新旧同句对比**每句依次为 R3 原版、R3 较强稳音、R3.1。4.34 秒起可听问句的尾音。29.10 秒起可听新版颤动更明显的一句。[完整时间表](docs/R31.md#试听时间表)
- [三种语气试听](examples/r31_delivery.wav)每句依次为默认、平静和轻快。19.48 秒起比较“落下了”的尾字。GitHub 无法直接播放时，可在文件页下载试听。

### 同一句切换版本

把仓库下载到本机，用浏览器打开 [examples/listen.html](examples/listen.html)。选择一组台词，点版本行或按数字键播放。打开盲听会隐藏名称并随机排序，听完点“揭晓版本”。音频完全在本机读取。GitHub 的代码预览页不执行播放器。

想把播放器和所有音频合成一个文件，运行 `python scripts/pack_listen.py`，打开 `aemeath_outputs/listen.html` 即可。打包只用 Python 标准库，无需下载模型。[试听说明及各组差异](docs/LISTEN.md)

想直接听错读和漏字，可下载[计数与弱读对照](examples/reading_trial.wav)。6.23 秒起对比“一”和“七”，24.16 秒起听“落下了”。[停顿实验](docs/READING.md)、[跨模型重建](docs/BRIDGE.md)和[新增稳音训练](docs/REFINER.md)保留了逐句数据。

## 试用 R3.3

双击 **`start_r33.bat`** 试用微调过的 32 kHz 解码器。先[听四句对照](examples/r33_compare.wav)，每句依次为 R3.1、R3.2、R3.3。72 句复测中，R3.3 的周期微扰和振幅微扰下降，声纹相似度提高，自动音质评分略降。默认入口仍使用 R3.1。

[用法、试听时间表与结果](docs/R33.md) · [逐句数据](docs/r33-held.csv) · [第五至七轮训练进度](docs/DECODER.md)

## 换用双模型朗读

计数、重复词或尾字容易错读时，可用 [双模型命令行](docs/DUAL.md) 再读一遍。先[听四句对照](examples/dual_reading.wav)。这条路径需要额外安装 CosyVoice 3 朗读资源，支持完整或短参考，也可加用 R3.2 稳音和声码器。

## 试用 R3.2

双击 **`start_r32.bat`**，输入中文，先用默认的较强稳音。R3.2 增加一个训练过的自适应稳音网络，另可在网页选择 BigVGAN 重建波形。两者可分别开关。要比较颤音，固定种子听同一句的句尾。要比较电音，留意元音的硬边和气声是否自然。

[如何使用与复测结果](docs/R32.md) · [听同一句三个版本](examples/r32_compare.wav) · [本地试听页](docs/LISTEN.md) · [32 kHz 解码器训练记录](docs/DECODER.md)

## R3.1 的变化

沿用 R3 第 6 轮语义模型和参考音。声学训练选用 181 段真实对白，配合训练文本的合成语义序列，重新组合声学参数和音色条件。中文默认启用较强稳音，可以独立切换语气和稳音档位。

[72 句新台词复测](docs/R31.md)中，每句用三个种子，五种设置共 1,080 条。R3.1 相对 R3 原版，周期微扰由 2.28% 降至 2.03%，短时音高残差由 0.625 降至 0.562 半音，剧情录音 CAM++ 相似度由 0.786 升至 0.815。两套转写对读字准确度的变化意见不一。

个别对白仍有颤动、电音、弱读和错读。两版都开较强稳音时，原版 R3 的平均短时音高残差更低。想保留问句起伏，可先把 R3.1 的稳音调到适中。更多细节见[同句原声比较及开发记录](docs/R31_DEV.md)、[上一版训练](docs/R3.md)和[句尾语调实验](docs/R31_TAIL.md)。

| 配置 | 语义模型 S1 | 声学模型 S2 | 默认参考录音 |
| --- | --- | --- | --- |
| **R3.3，试用** | [共用 R3 第 6 轮](models/r3/aemeathR3-e6.ckpt) | [MX3](models/r31/aemeathR31Pro.pth) ＋ [SG2](models/r32/refiner.safetensors) ＋ [解码器增量](models/r33/decoder.safetensors) | [story_301.wav](models/reference/story_301.wav) |
| **R3.2，试用** | [共用 R3 第 6 轮](models/r3/aemeathR3-e6.ckpt) | [共用 MX3](models/r31/aemeathR31Pro.pth) ＋ [SG2](models/r32/refiner.safetensors) | [story_301.wav](models/reference/story_301.wav) |
| **R3.1，默认** | [共用 R3 第 6 轮](models/r3/aemeathR3-e6.ckpt) | [v2Pro MX3](models/r31/aemeathR31Pro.pth) | [story_301.wav](models/reference/story_301.wav) |
| R3 | [第 6 轮](models/r3/aemeathR3-e6.ckpt) | [v2Pro 第 12 轮](models/r3/aemeathR3Pro_e12_s480.pth) | [story_301.wav](models/reference/story_301.wav) |
| R2 | [第 4 轮](models/r2/aemeathR2-e4.ckpt) | [第 8 轮](models/r2/aemeathR2_e8_s368.pth) | [story_153.wav](models/reference/story_153.wav) |
| E20 | [第 20 轮](models/s1/aemeath-e20.ckpt) | [第 20 轮](models/s2/aemeath_e20.pth) | [basic_121029.wav](models/reference/basic_121029.wav) |

## 在 Windows 上运行

需要 Git LFS、Python 3.11、推理依赖和两个通用预训练模型。首次安装请按[安装指南](docs/INSTALLATION.md)准备环境。完整训练音轨、训练切片和通用预训练模型没有随仓库发布。

```powershell
git lfs install
git clone https://github.com/1983879947-ctrl/AemeathVoice.git
cd AemeathVoice
git lfs pull
py -3.11 scripts/verify_models.py
```

准备好依赖和通用模型后，双击 **`start.bat`** 启动 R3.1。也可以用 `start_r31.bat` 固定 R3.1，或用 `start_r3.bat` 对照 R3 原版。**`start_r2.bat`** 和 **`start_e20.bat`** 分别启动 R2 和 E20。浏览器会在服务就绪后打开 [本地控制台](http://127.0.0.1:9880/)。切换前用 `Ctrl+C` 停掉当前服务。

已有旧版的用户可在仓库目录运行 `git pull --ff-only` 和 `git lfs pull`。若旧版通用模型已在[支持的目录](docs/INSTALLATION.md)，可直接复用。历史 [v1.0.0 EXE](README_EXE.md) 缺少模型分卷，获取 R3.1 请使用当前源码。

## 调用方式

- [网页和命令行](docs/USAGE.md) 介绍如何导出 WAV、更换参考录音、处理长句。
- [音高稳定](docs/STABILITY.md)可以减轻局部颤动，支持网页、命令行和 API。R3.1 的中文默认使用较强稳音，原版 R3 默认关闭。可先听[原版关闭和适中对比](examples/r3_stability.wav)。
- [中文择优](docs/REVIEW.md) 可选装本地校对模型，为每段台词生成 2 至 4 个版本，再选出一段。可先听[单次和三选一对比](examples/r3_review.wav)。
- [HTTP API](docs/API.md) 提供 PowerShell 与 Python 示例。访问 [健康检查](http://127.0.0.1:9880/health) 可确认模型、参考录音和计算设备。
- [文件清单](models/MANIFEST.json) 列出四组配置的权重、默认参考录音和 SHA-256 校验值。[常见问题](docs/TROUBLESHOOTING.md) 收录安装与发音排查方法。

## 正在验证的改进

- [解码前稳音](docs/REFINER.md)附四句试听，可检查颤音变化、数词错读和尾字漏读。
- [波形重建与分频试听](docs/RESYNTHESIS.md)比较原输出和不同声码器的音色。这些实验没有改变 R3.1 的默认处理。

## 早期版本和训练试听

- [R3 四句](examples/aemeath_r3.wav)共 16.6 秒。依次是自我介绍、像小猫的云、“快走吧”和“舍不得”。取自本机 HTTP 接口，固定种子 17，只在句间加了 480 毫秒静音。
- [旧版同句对比](examples/r3_holdout.wav)的顺序是 R2、R3（候选 A）、候选 B。每句都听三个版本，做了等响度处理。28.60 秒起可检查“快走吧”是否读全，36.34 秒起可比较“晚安，做个好梦”的句尾。[试听时间表](docs/R3.md#试听顺序与已知问题)
- [听 R3、MX3 和 C2](examples/r31_compare.wav) · [R3.1 开发进度与 840 条逐句数据](docs/R31_DEV.md)。16.36 秒起可比较“落下了”的尾字。
- [听 R3 与三个训练候选的四组对比](examples/r3_tuning.wav) · [查看各句起始时间和 1,320 条测量](docs/R3_TUNING.md)。
- [听 R2 三句](examples/aemeath_r2.wav) · [听 E20 和 R2](examples/e20_vs_r2.wav) · [R2 训练记录](docs/R2.md)。GitHub 无法直接播放时，可在文件页下载试听。

## 作者与使用范围

项目由一行日辉发起并主导，训练、推理和评测在本地完成，部分代码、数据整理与文档由 AI 辅助完成。感谢 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 和[库洛游戏](https://www.kurogames.com/)。

代码许可见 [LICENSE](LICENSE)。角色、游戏录音等素材的权利归相应权利人所有。模型及示例仅供个人学习研究，请勿商用或冒充官方发布。
