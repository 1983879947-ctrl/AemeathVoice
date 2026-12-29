# 常见问题

[安装指南](INSTALLATION.md) · [使用方法](USAGE.md) · [测试记录](R31.md)

## 权重只有一百多字节，或者启动报反序列化错误

在仓库根目录执行下列命令，确认当前拿到了实际权重。校验不通过时先保留自己的修改，不要直接覆盖自训文件。

```powershell
git lfs install
git lfs pull
py -3.11 scripts/verify_models.py
```

## 提示缺少 BERT 或 cnHubert

检查 `AemeathVoice_Portable/models/pretrained/` 下的两个完整目录。若根目录已有 `models/pretrained/`，程序会优先读它。两个通用模型需放在同一处。参见[安装第三步](INSTALLATION.md)。

## 依赖已安装，启动却提示找不到包

`start.bat` 优先使用项目内 `.venv`，其次查找便携 Python，最后使用 `py -3.11`。请用同一解释器安装依赖和启动。例如运行 `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` 后，用 `.\.venv\Scripts\python.exe scripts/launch_aemeath_api.py` 启动。

## 控制台打不开或显示旧版

确认服务窗口没有报错，等待权重加载完毕，访问 [健康检查](http://127.0.0.1:9880/health)。R3.1 应显示 `aemeath-r31-s1e6-mx3` 和 `story_301.wav`。若意外加载旧版，先执行 `git lfs pull` 和 `python scripts/verify_models.py --profile r31`，再用 `start_r31.bat` 启动。R3 应显示 `aemeath-r3-s1e6-pro12` 和 `story_301.wav`。若显示 R2，检查是否有 `models/r3/manifest.json`，确认权重已下载，并检查 `--r2` 和环境变量 `AEMEATH_VARIANT`。R2 应显示 `aemeath-r2-s1e4-s2e8` 和 `story_153.wav`。如果显示 E20，请检查是否使用了 `--original`，或在环境中设置了 `AEMEATH_VARIANT=original`。端口占用时可运行 `.\start.bat --port 9881`。切换模型前先在原服务窗口按 `Ctrl+C`。

## 音量起伏、个别电音或漏读

先用默认参考和短句复测。自定义参考需为干净人声，并填写对应逐字稿。多音字问题可检查启动日志是否显示 G2PW 已启用。尽量将数字、单位读法写成中文，避免把单个字孤立在多句末尾。长文按自然停顿加标点。若 R3 系列提示多次生成异常，请缩短出错的句子或换种子，检查是否含大段重复字符。当前仍需逐句试听，详见[新句复测和已知限制](R31.md)。

## 语气选项不可用

平静和轻快需要 R3.1、中文和默认参考音。请检查 `/health` 中的 `variant` 与 `deliveries`，使用自定义参考时选择默认语气。若网页提示已回退，说明整段已用默认语气重试，可缩短句子或换种子。语气文件损坏时先运行 `python scripts/verify_models.py --profile r31`。

## 没有显示中文择优

确认当前是 R3.1 或 R3 中文，运行 `python scripts/setup_review.py --check` 离线检查校对文件。安装和使用步骤见[中文择优](REVIEW.md)。
