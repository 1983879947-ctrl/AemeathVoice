# 更新日志

所有重要的项目变更都会记录在此。

格式基于 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### 新增

- [R3.3 试用版](docs/R33.md)加入 32 kHz 解码器增量、[四句试听](examples/r33_compare.wav)和 1,944 行同句对照。通过 `start_r33.bat` 或 `--r33` 选择，保留 R3.1 默认入口。
- [解码器训练记录](docs/DECODER.md)补齐第五、六轮结果和第七轮流程验证，分别保留第六轮第 3,675 和 4,200 步实验权重。
- [R3.2 试用版](docs/R32.md)增加 SG2 自适应稳音网络，网页、命令行和 API 均支持。保留 R3.1 默认启动方式。
- 可选 BigVGAN 波形重建，提供校验安装脚本和[同句对比](docs/VOCODER.md)。

- 增加独立的[双模型朗读](docs/DUAL.md)入口，提供三种本机朗读提示、交互模式、可选稳音和同句盲听。

### 计划中
- 添加 LoRA 训练脚本
- 支持流式 HTTP API（WebSocket）
- 模型量化版本（int8）

## [1.3.0] - 2026-12-30

### R3.1

- 发布 MX3 声学权重，复用 R3 第 6 轮语义模型和中文参考音。完整安装时自动选择 R3.1，保留 `start_r3.bat` 供对照。
- 网页、命令行和 HTTP 支持[音高稳定](docs/STABILITY.md)以及[语气选择](docs/R31_DELIVERY.md)。R3.1 中文默认使用较强稳音，原版 R3 保留关闭设置。
- [五句成品和同句对比](docs/R31.md)同时给出 72 句新台词的 1,080 条测量，标明极短句、尾字和局部颤音问题。附[开发集与留出原声对照](docs/R31_DEV.md)。
- 校验脚本检查共享的语义权重、语气预设与文件清单。两套 HTTP 入口均报告实际语气，以及是否因生成异常而回退。

## [1.2.0] - 2026-12-30

### R3 中文重训版

- 更新默认语义模型、v2Pro 声学模型和剧情参考，保留 `start_r2.bat`、`start_e20.bat` 和命令行切换。
- 修正语义训练的填充位置和句尾目标。默认参考的语义提示及五段对白的音色条件随声学模型打包。
- 加入中文分段、异常循环和提前结束重试、逐段响度调整。网页、CLI 和 API 支持输入种子。
- 可选安装本地识别与音色检查模型，为每段中文选择一个完整候选。
- 发布 [20 句复测](docs/R3.md)和 [40 句独立复测](docs/R3_STRESS.md)，附 540 条逐句记录、试听、统计脚本与推理测试。

## [1.1.0] - 2026-12-28

### R2 重训版

- 重新切分并标注完整剧情音轨，使用 183 条训练录音和 14 条独立验证录音。默认选择语义第 4 轮与声学第 8 轮，详见[选型和评测](docs/R2.md)。
- 默认使用纯对白参考 `story_153.wav`。保留 E20 权重，搭配 `basic_121029.wav`，可通过 `start_e20.bat` 或 `--original` 切换。
- 增加[三句试听](examples/aemeath_r2.wav)和[同句对比](examples/e20_vs_r2.wav)，控制台和健康检查显示当前模型与参考录音。
- 更新源码启动、单句合成和[安装说明](docs/INSTALLATION.md)，增加权重及参考音频 SHA-256 校验。旧版 EXE 未重新打包。

## [1.0.0] - 2026-09-02

### 新增
- 🎉 首次发布爱弥斯语音克隆模型
- 提供 20 epoch 训练的 S1 / S2 模型
- CLI 推理工具 `scripts/aemeath_say.py`
- FastAPI HTTP 服务 `scripts/inference_api.py`
- 完整文档（安装 / 使用 / 训练 / API / 故障排查 / 上传指南）
- GitHub Actions CI 配置
- Hugging Face 模型卡片
- 2 个示例音频输出（《将进酒》《再别康桥》）

### 修复
- 兼容 Python 3.12（jieba_fast / G2PW / torchcodec 补丁）
- 兼容 Windows + RTX 50 系 GPU
- PyTorch 2.6+ weights_only 加载问题

### 训练细节
- 训练数据：192 wav（25.7 分钟）
- 预训练底座：s1bert25hz-5kh-longer (epoch 12) + s2G2333k
- 训练硬件：RTX 5070 Ti 12GB
- 训练时长：约 10 分钟/epoch

[Unreleased]: https://github.com/your-username/AemeathVoice/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/your-username/AemeathVoice/releases/tag/v1.0.0
