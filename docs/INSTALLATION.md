# Windows 安装指南

[返回首页](../README.md) · [网页和命令行](USAGE.md) · [常见问题](TROUBLESHOOTING.md)

以下命令在 PowerShell 中执行。验证环境为 Windows、Python 3.11、PyTorch 2.11.0+cu128、NVIDIA RTX 5070 Ti Laptop GPU。可复用已有环境。项目自带精简推理代码，无需另行克隆完整的 GPT-SoVITS。

## 1. 获取角色权重

安装 [Git](https://git-scm.com/download/win)、[Git LFS](https://git-lfs.com/) 和 Python 3.11，然后执行以下命令。

```powershell
git lfs install
git clone https://github.com/1983879947-ctrl/AemeathVoice.git
cd AemeathVoice
git lfs pull
py -3.11 scripts/verify_models.py
```

已有仓库可以在项目根目录运行 `git pull --ff-only`、`git lfs pull`，再运行校验脚本。它会核对 R3.3、R3.2、R3.1、R3、R2、E20 的权重和参考录音，另验三版共享的语气文件。只检查 R3.1 可加 `--profile r31`。只检查 R3.2 可加 `--profile r32`。R3.1 复用 `models/r3/` 下的语义权重。如果权重只有一百多字节，请检查 Git LFS。

## 2. 准备 Python 环境

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

上述示例使用 CUDA 12.8 的 PyTorch 轮子。其他环境请按 [PyTorch 安装指引](https://pytorch.org/get-started/locally/) 选择匹配的构建。无 CUDA 时服务会尝试用 CPU，速度会慢一些。本轮验证使用 CUDA。

## 3. 准备中文通用模型

除了仓库里的角色权重，推理还需要中文 RoBERTa 和 HuBERT。两者来自 [GPT-SoVITS 通用预训练模型](https://huggingface.co/lj1995/GPT-SoVITS/tree/main)。在仓库根目录运行以下命令只下载这两个目录。

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='lj1995/GPT-SoVITS', allow_patterns=['chinese-hubert-base/*', 'chinese-roberta-wwm-ext-large/*'], local_dir='AemeathVoice_Portable/models/pretrained')"
```

也可以从已有安装复制 [chinese-hubert-base](https://huggingface.co/lj1995/GPT-SoVITS/tree/main/chinese-hubert-base) 和 [chinese-roberta-wwm-ext-large](https://huggingface.co/lj1995/GPT-SoVITS/tree/main/chinese-roberta-wwm-ext-large) 的完整目录，包括配置、权重和分词文件。已有 `models/pretrained/` 时服务会优先从那里读取，请将两个目录放在同一位置。

**建议启用 G2PW**，有助于处理中文多音字。可以单独下载旧版的 [G2PW 文本资源分卷](https://github.com/1983879947-ctrl/AemeathVoice/releases/download/v1.0.0/AemeathVoice_v1.0.0_part3_g2pw_text.zip)，将其中的 `text/G2PWModel` 目录放到 `AemeathVoice_Portable/text/` 下。没有这组文件时会使用 pypinyin。R3 和 R2 的试听和评测均使用了 G2PW。

```text
AemeathVoice_Portable/
├── models/pretrained/
│   ├── chinese-hubert-base/
│   └── chinese-roberta-wwm-ext-large/
└── text/G2PWModel/
    ├── g2pW.onnx
    └── … 其他配置和词表
```

## 4. 启动并确认模型

双击 `start.bat`，或者在项目根目录运行下列命令。

```powershell
.\.venv\Scripts\python.exe scripts/launch_aemeath_api.py --open
```

启动器优先使用 `.venv`，其次查找便携 Python，最后调用 `py -3.11`。首次加载需等待一段时间。打开 [控制台](http://127.0.0.1:9880/) 输入一句中文，在 [健康检查](http://127.0.0.1:9880/health) 确认 `model` 为 `aemeath-r31-s1e6-mx3`、`reference` 为 `story_301.wav`。

自动模式下，若只下载了 R3 的完整权重和参考录音，可以继续使用 R3。试用 [R3.3](R33.md) 可先运行 `python scripts/verify_models.py --profile r33`，再双击 `start_r33.bat`。R3.3 在 R3.2 的依赖上增加仓库内的解码器增量。试用 [R3.2](R32.md) 可双击 `start_r32.bat`，它共用 R3 语义权重、R3.1 声学权重和语气文件，需要安装 `safetensors`。额外的 BigVGAN 仅在选择重建波形时使用。试用[双模型朗读](DUAL.md)需另外安装 `requirements-dual.txt` 和约 3.44 GB 的朗读资源。要固定版本，双击 `start_r31.bat` 或加 `--r31` 指定 R3.1。使用 `start_r3.bat` 或 `--r3` 启动原版 R3。

按 `Ctrl+C` 关闭服务。R2 可用 `start_r2.bat` 或 `--r2` 启动，E20 可用 `start_e20.bat` 或 `--original` 启动。若端口被占用，可加 `--port 9881`。

若需要多次合成择优，可另行[准备校对资源](REVIEW.md)。只用单次合成可跳过这一步。
