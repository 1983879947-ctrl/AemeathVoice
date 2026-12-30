# 离线同句试听

[播放器](../examples/listen.html) · [打包脚本](../scripts/pack_listen.py) · [返回项目](../README.md)

用浏览器打开本机仓库中的 `examples/listen.html`。在 GitHub 网页上直接点 HTML 只能看到代码。播放器读取同文件夹下的 `listen-data.js` 和 WAV 文件，所有示例都已经合成，不需要安装推理环境。

还可以把音频嵌入一个随身文件。在仓库根目录运行以下命令，生成 `aemeath_outputs/listen.html`，即可单独移动或复制。

```powershell
python scripts/pack_listen.py
```

## 怎么比较

- 点任一波形或版本名播放单段，再点一次停止。按 1 至 4 可直接选版本，左右方向键切换句子，Esc 停止。点“依次播放”会按界面顺序连播同一句。
- 打开“盲听”时隐藏版本名并打乱顺序。多听几次再揭晓，本句顺序保持不变。点“重新盲听”或换句时重新随机。页面不记录打分，也不会上传试听数据。
- 可以先听一遍内容，再听起音、长元音和收尾。第一遍记下漏字和重复的字，第二遍留意单个音节里是否出现快速抖动、金属感或断裂，最后比较语气是否自然。波形分别按自身峰值缩放，不能据图比较实际响度。
- 页面只做切换和播放，使用已发布的 32 kHz 单声道 PCM 音频。部分示例保留了错读或效果较差的版本，方便复查问题。

## 对照组

| 对照内容 | 可单独下载的 WAV | 实验记录 |
| --- | --- | --- |
| R3.2 同句试听 | [R3.1、R3.2、R3.2 加 BigVGAN](../examples/r32_compare.wav) | [稳音、音色与取舍](R32.md) |
| 双模型朗读 | [R3.1、完整参考、短参考](../examples/dual_reading.wav) | [命令行和试听位置](DUAL.md) |
| 从 R3 到 R3.1 | [R3、R3 较强稳音、R3.1](../examples/r31_holdout.wav) | [72 句复测](R31.md) |
| 声码器与稳音 | [R3.1、V0、VR](../examples/vocoder24.wav) | [BigVGAN 重建](VOCODER.md) |
| 更换朗读模型，保留 R3.1 的声音 | [R3.1、SM、BR](../examples/bridge_trial.wav) | [跨模型重建](BRIDGE.md) |
| 计数、尾字和粘字 | [原版、前停顿、末尾延长](../examples/reading_trial.wav) | [停顿试验](READING.md) |
| 加入声纹训练后的音色与换气 | [R3.1、BR、BX](../examples/bridge_colour.wav) | [声纹对照](BRIDGE.md#用声纹约束降低抖动) |
| 解码前稳音 | [R3.1、RF3、RF3b](../examples/r31_refine.wav) | [稳音网络](REFINER.md) |
| 更换语气 | [默认、平静、轻快](../examples/r31_delivery.wav) | [语气档位](R31_DELIVERY.md) |
| 更换整套语音模型 | [R3.1、两版 CosyVoice 3](../examples/alternative_voices.wav) | [朗读实验](ALTERNATIVE.md) |
| 重新生成波形 | [对照音频](../examples/r31_resynthesis.wav) | [声码器试验](RESYNTHESIS.md) |
| 组合频段 | [对照音频](../examples/r31_bands.wav) | [频段对比](RESYNTHESIS.md) |

## 校验

`python scripts/pack_listen.py --check` 会重新读取音频并核对采样率、停顿、每段时长、波形包络和 SHA-256。需要自定输出路径时用 `--output 路径.html`。更新示例时，先复核台词和每一段起点，再用 `--refresh --check` 重建索引。

试听以少数代表性片段呈现，主观感受因播放设备和听者偏好而异。表中部分实验版本只提供对照样本，未接入默认推理服务。
