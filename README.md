# 爱弥斯语音 · Aemeath Voice

在本机合成《鸣潮》爱弥斯的中文语音。**默认使用 R3**，支持网页试听和下载 32 kHz WAV，也可以用命令行或 HTTP API 调用。保留 R2 和 E20 供对照。

[听 R3 四句](examples/aemeath_r3.wav) · [听同一台词的三个版本](examples/r3_holdout.wav) · [安装指南](docs/INSTALLATION.md) · [训练与评测](docs/R3.md) · [更新日志](CHANGELOG.md)

## 先听哪一段

- **R3 四句**共 16.6 秒。依次是自我介绍、像小猫的云、“快走吧”和“舍不得”。取自本机 HTTP 接口，固定种子 17，只在句间加了 480 毫秒静音。
- **同句对比**的顺序是 R2、R3（候选 A）、候选 B。每句都听三个版本，做了等响度处理。28.60 秒起可检查“快走吧”是否读全，36.34 秒起可比较“晚安，做个好梦”的句尾。[试听时间表](docs/R3.md#试听顺序与已知问题)
- [听 R3、MX3 和 C2](examples/r31_compare.wav) · [R3.1 开发进度与 840 条逐句数据](docs/R31_DEV.md)。16.36 秒起可比较“落下了”的尾字。
- [听 R3 与三个训练候选的四组对比](examples/r3_tuning.wav) · [查看各句起始时间和 1,320 条测量](docs/R3_TUNING.md)。三个候选仍在测试中。
- [听 R2 三句](examples/aemeath_r2.wav) · [听 E20 和 R2](examples/e20_vs_r2.wav) · [R2 训练记录](docs/R2.md)。GitHub 无法直接播放时，可在文件页下载试听。

## R3 的变化

使用 236 条对白重训语义模型，修正填充位置和句尾训练目标。声学模型改为 GPT-SoVITS v2Pro，选出 154 条录音训练，固定波形生成器。更换参考台词，合并五段对白的音色特征。推理时按中文标点分段，检测明显的拖音、循环和提前结束，逐段调整整体响度。

| 配置 | 语义模型 S1 | 声学模型 S2 | 默认参考录音 |
| --- | --- | --- | --- |
| R3，默认 | [第 6 轮](models/r3/aemeathR3-e6.ckpt) | [v2Pro 第 12 轮](models/r3/aemeathR3Pro_e12_s480.pth) | [story_301.wav](models/reference/story_301.wav) |
| R2 | [第 4 轮](models/r2/aemeathR2-e4.ckpt) | [第 8 轮](models/r2/aemeathR2_e8_s368.pth) | [story_153.wav](models/reference/story_153.wav) |
| E20 | [第 20 轮](models/s1/aemeath-e20.ckpt) | [第 20 轮](models/s2/aemeath_e20.pth) | [basic_121029.wav](models/reference/basic_121029.wav) |

**测试范围**　20 条新台词各用 3 个种子合成。R2 到 R3 的平均短时音高残差从 0.834 降至 0.668 半音，剧情留出录音的说话人相似度从 0.774 升至 0.816。两种识别器均测到较少的音节差异。逐周期频率微扰未下降，另一组留出录音上的两套声纹评估结果也不一致。仍可能有电音、颤音、语气词漏读和多音字错误。[查看逐句数据与局限](docs/R3.md#20-句新台词复测)

另用 [40 句新台词独立复测](docs/R3_STRESS.md)，R3 相对 R2 的短时音高残差低约 19%。[听四组同句对照](examples/r3_stress.wav)时，每组顺序为 R2、R3、实验版 M05。

## 在 Windows 上运行

需要 Git LFS、Python 3.11、推理依赖和两个通用预训练模型。首次安装请按[安装指南](docs/INSTALLATION.md)准备环境。完整训练音轨、训练切片和通用预训练模型没有随仓库发布。

```powershell
git lfs install
git clone https://github.com/1983879947-ctrl/AemeathVoice.git
cd AemeathVoice
git lfs pull
py -3.11 scripts/verify_models.py
```

准备好依赖和通用模型后，双击 **`start.bat`** 启动 R3。**`start_r2.bat`** 和 **`start_e20.bat`** 分别启动 R2 和 E20。浏览器会在服务就绪后打开 [本地控制台](http://127.0.0.1:9880/)。切换前用 `Ctrl+C` 停掉当前服务。

已有旧版的用户可在仓库目录运行 `git pull --ff-only` 和 `git lfs pull`。若旧版通用模型已在[支持的目录](docs/INSTALLATION.md)，可直接复用。历史 [v1.0.0 EXE](README_EXE.md) 缺少模型分卷，获取 R3 请使用当前源码。

## 调用方式

- [网页和命令行](docs/USAGE.md) 介绍如何导出 WAV、更换参考录音、处理长句。
- [音高稳定](docs/STABILITY.md)可以减轻局部颤动，支持网页、命令行和 API。可先听[关闭和适中对比](examples/r3_stability.wav)。
- [中文择优](docs/REVIEW.md) 可选装本地校对模型，为每段台词生成 2 至 4 个版本，再选出一段。可先听[单次和三选一对比](examples/r3_review.wav)。
- [HTTP API](docs/API.md) 提供 PowerShell 与 Python 示例。访问 [健康检查](http://127.0.0.1:9880/health) 可确认模型、参考录音和计算设备。
- [文件清单](models/MANIFEST.json) 列出三组权重、默认参考录音和 SHA-256 校验值。[常见问题](docs/TROUBLESHOOTING.md) 收录安装与发音排查方法。

## 作者与使用范围

项目由一行日辉发起并主导，训练、推理和评测在本地完成，部分代码、数据整理与文档由 AI 辅助完成。感谢 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 和[库洛游戏](https://www.kurogames.com/)。

代码许可见 [LICENSE](LICENSE)。角色、游戏录音等素材的权利归相应权利人所有。模型及示例仅供个人学习研究，请勿商用或冒充官方发布。
