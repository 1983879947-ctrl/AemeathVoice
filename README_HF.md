---
language:
  - zh
tags:
  - text-to-speech
  - gpt-sovits
  - chinese
pipeline_tag: text-to-speech
model_name: Aemeath Voice R2
---

# Aemeath Voice R2 · 爱弥斯中文语音

此文件为模型卡。角色权重通过 [GitHub 仓库](https://github.com/1983879947-ctrl/AemeathVoice) 的 Git LFS 提供。安装方法见[源码版指南](https://github.com/1983879947-ctrl/AemeathVoice/blob/main/docs/INSTALLATION.md)。

模型以 GPT-SoVITS v2 为底座，在 183 条约 16 分 29 秒的中文剧情对白上微调。另留 14 条用于验证。推理选用 S1 第 4 轮和 S2 第 8 轮，搭配 `story_153.wav`，参考文字为“你就是太严肃想太多啦，才老是沉着脸。”

适合中文短句实验。长段落应手动切分，注意短尾词漏读、个别发音含混、句内音量变化和电子音。详见[评测方法和示例](https://github.com/1983879947-ctrl/AemeathVoice/blob/main/docs/R2.md)。

由一行日辉发起，供个人学习研究。游戏角色与相关音频的权利归相应权利人所有，请勿商用或冒充官方。
