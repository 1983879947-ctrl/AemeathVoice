# Windows 旧版 EXE 说明

当前推荐按[安装指南](docs/INSTALLATION.md)运行源码版。`start.bat` 使用 R2，`start_e20.bat` 使用 E20。两个入口共用项目中的 Python 环境和通用预训练模型。

[历史 v1.0.0 Release](https://github.com/1983879947-ctrl/AemeathVoice/releases/tag/v1.0.0) 发布于 R2 之前。本次核对时，页面只提供运行时分卷和 G2PW 文本资源分卷，缺少第 2 个模型分卷。仅下载第 1 和第 3 个分卷无法组装完整旧版。第 3 个分卷中的 `text/G2PWModel` 仍可按[资源准备步骤](docs/INSTALLATION.md)用于源码版。

本次更新未重新打包 EXE。已安装的旧版不会随 GitHub 源码自动切换权重。要确认当前模型，请在运行源码版后查看 [本地健康检查](http://127.0.0.1:9880/health)。

[返回项目首页](README.md)
