# 爱弥斯语音 · Aemeath Voice

用 GPT-SoVITS v2 在本机合成《鸣潮》角色爱弥斯的中文语音。**默认使用 R2 重训版**，可以在浏览器里输入台词、试听和下载 WAV，也可以通过命令行或 HTTP API 调用。旧版 E20 可随时切换。

[试听 R2 三句](examples/aemeath_r2.wav) · [同一句对比，先 E20 后 R2](examples/e20_vs_r2.wav) · [安装指南](docs/INSTALLATION.md) · [训练和测试记录](docs/R2.md) · [更新日志](CHANGELOG.md)

[试听 R3 四句原声](examples/aemeath_r3.wav) · [试听 R3 新台词对比](examples/r3_holdout.wav) · [20 句、三个随机种子的复测](docs/R3.md#20-句新台词复测) · [查看 R3 音质改进进度](docs/R3.md)　当前默认模型仍为 R2。

## 先听哪一段

**同句对比**朗读的是“等雨停了，我想再去看看那片开满鲜花的山坡。” 两次合成使用同一个随机种子。E20 和 R2 分别使用各自的默认参考录音，听到的是两组配置的整体差异。

**三句试听**依次是自我介绍、雨后的山坡和透过云层的阳光。三段均来自实际 API 输出，句间插入 350 毫秒静音，没有额外调整响度。若 GitHub 页面无法直接播放，请点文件页的下载按钮。

## R2 改了什么

原先的战斗语音混有机械音。这次改用约 3.91 秒的剧情对白，重新切分和标注完整中文剧情音轨。筛出 183 条、约 16 分 29 秒用于训练，另留 14 条做验证。语义模型和声学模型都从 GPT-SoVITS v2 预训练权重重新微调。

| 配置 | 语义模型 S1 | 声学模型 S2 | 默认参考录音 |
| --- | --- | --- | --- |
| R2，默认 | [第 4 轮](models/r2/aemeathR2-e4.ckpt) | [第 8 轮](models/r2/aemeathR2_e8_s368.pth) | [story_153.wav](models/reference/story_153.wav) |
| E20，旧模型 | [第 20 轮](models/s1/aemeath-e20.ckpt) | [第 20 轮](models/s2/aemeath_e20.pth) | [basic_121029.wav](models/reference/basic_121029.wav) |

**实测范围**　5 条新句和 14 条留出文本均生成了有效的 32 kHz WAV。逐句整体响度在 −20.91 至 −19.79 LUFS 之间。句内仍可能忽轻忽重，个别短尾词会漏读，也可能有发音含混或电音。建议按短句生成并逐句试听。[查看测试方法和漏读实例](docs/R2.md)

## 在 Windows 上运行

需要 Git LFS、Python 3.11、推理依赖和两个通用预训练模型。首次安装请按[安装指南](docs/INSTALLATION.md)准备环境。完整训练音轨、训练切片和通用预训练模型没有随仓库发布。

```powershell
git lfs install
git clone https://github.com/1983879947-ctrl/AemeathVoice.git
cd AemeathVoice
git lfs pull
py -3.11 scripts/verify_models.py
```

准备好依赖和通用模型后，双击 **`start.bat`** 启动 R2。双击 **`start_e20.bat`** 可单独启动旧版。浏览器会在服务就绪后打开 [本地控制台](http://127.0.0.1:9880/)。切换前用 `Ctrl+C` 停掉当前服务。

已有旧版的用户可在仓库目录运行 `git pull --ff-only` 和 `git lfs pull`。若旧版通用模型已在[支持的目录](docs/INSTALLATION.md)，可直接复用。历史 [v1.0.0 EXE](README_EXE.md) 缺少模型分卷，获取 R2 请使用当前源码。

## 调用方式

- [网页和命令行](docs/USAGE.md) 介绍如何导出 WAV、更换参考录音、处理长句。
- [HTTP API](docs/API.md) 提供 PowerShell 与 Python 示例。访问 [健康检查](http://127.0.0.1:9880/health) 可确认模型、参考录音和计算设备。
- [文件清单](models/MANIFEST.json) 列出两组权重、默认参考录音和 SHA-256 校验值。[常见问题](docs/TROUBLESHOOTING.md) 收录安装与发音排查方法。

## 作者与使用范围

项目由一行日辉发起并主导，训练、推理和评测在本地完成，部分代码、数据整理与文档由 AI 辅助完成。感谢 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 和[库洛游戏](https://www.kurogames.com/)。

代码许可见 [LICENSE](LICENSE)。角色、游戏录音等素材的权利归相应权利人所有。模型及示例仅供个人学习研究，请勿商用或冒充官方发布。
