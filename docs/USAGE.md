# 网页和命令行

首次使用请先完成[安装](INSTALLATION.md)。以下命令在仓库根目录执行。

试用新版波形解码器可加 [`--r33`](R33.md)。要单独试用自适应稳音，可加 `--r32`。要比较重建后的音质，请按 [R3.2 说明](R32.md) 校验或安装可选声码器，然后选择网页的 BigVGAN，或在命令行加 `--vocoder bigvgan`。

## 在浏览器中合成

1. 双击 `start.bat`，等待 [本地控制台](http://127.0.0.1:9880/) 打开。状态栏会显示当前模型、参考文件和设备。
2. 输入一句中文，例如“等雨停了，我想再去看看那片开满鲜花的山坡。” 先保留默认采样参数。
3. 点击合成，试听后选择“下载 WAV”。随机种子留空时每次重新抽取，播放器下方会显示本次使用的种子。按 `Ctrl+C` 停止服务。
4. 要对比版本，先关闭服务，再双击 `start_r33.bat`、`start_r32.bat`、`start_r31.bat`、`start_r3.bat`、`start_r2.bat` 或 `start_e20.bat`，输入相同文字和种子。

六组配置均使用纯对白参考，服务会自动配对台词。R3.3、R3.2、R3.1 和 R3 的 `story_301.wav` 对应“阿列夫一…要解决它的问题，不会太容易。” 这四个版本的默认音色特征已随各自声学权重打包，更换参考可以改变语气，保留训练时的说话人向量。R2 的 `story_153.wav` 对应“你就是太严肃想太多啦，才老是沉着脸。” E20 的 `basic_121029.wav` 对应“和坏人讲不通道理的时候，就得火力压制嘛。所以，最近我在研究新的光炮射击阵列。”

R3.3、R3.2 和 R3.1 的默认参考提供[默认、平静、轻快](R31_DELIVERY.md)三种语气。想听偏慢的对白可先试“平静”。切换到自定义参考或非中文时，请保留默认语气。若预设连续生成异常，程序会提示并以默认语气重试整段。

[R3.3](R33.md)、[R3.2](R32.md) 和 R3.1 中文默认启用较强[音高稳定](STABILITY.md)，R3 原版默认关闭。问句过平可先改为适中，再按同一个种子试听。稳音可与本地择优同时使用，不需要额外下载稳音模型。

## 直接生成文件

命令行会自己加载模型，无需启动浏览器或 HTTP 服务。省略 `--output` 时，文件保存在仓库的 `aemeath_outputs/` 下。

```powershell
.\.venv\Scripts\python.exe scripts/aemeath_say.py --r31 --seed 83 --text "嗯，能和你一起回家，真好。" --output r31.wav
.\.venv\Scripts\python.exe scripts/aemeath_say.py --r31 --delivery calm --seed 17 --text "今天想和你分享一个小秘密。" --output calm.wav
.\.venv\Scripts\python.exe scripts/aemeath_say.py --r3 --seed 17 --text "今天想和你分享一个小秘密。" --output r3.wav
.\.venv\Scripts\python.exe scripts/aemeath_say.py --r2 --seed 17 --text "今天想和你分享一个小秘密。" --output r2.wav
.\.venv\Scripts\python.exe scripts/aemeath_say.py --original --seed 17 --text "今天想和你分享一个小秘密。" --output e20.wav
```

R3.3、R3.2 和 R3.1 的 `--delivery` 可选 `default`、`calm`、`bright`。在 R3 系列命令中加上 `--stability balanced` 可选择适中档。可用值为 `off`、`light`、`balanced`、`strong`。

`--seed` 可选。使用固定种子便于同机对照，设备、依赖或模型变化仍可能使结果不同。

若只想比较参考录音，用 R2 权重搭配 E20 的纯对白参考。

```powershell
.\.venv\Scripts\python.exe scripts/aemeath_say.py --r2 --seed 17 --text "今天想和你分享一个小秘密。" --ref-audio basic_121029.wav --output r2_alt.wav
```

使用自己的录音时，准备 3 至 10 秒干净、单人、无背景音乐的中文对白，使用 `--ref-audio` 指定文件，`--ref-text` 填写录音逐字稿。参考文字与待合成文字分别填写。

## 获得更稳定的结果

安装[可选校对模型](REVIEW.md)后，可用网页的“中文择优”或 `--drafts 3` 在同一段的三个版本中选一个。它会增加延迟，识别差异提示只供参考。

- R3 系列中文会在超过 38 个字符时优先按标点分句。每段分别检查时长和循环，异常时重试，最多生成三次。手动加标点有助于控制停顿。旧版长文建议自行分句。
- 数字、日期和缩写尽量按希望听到的读法写成中文。多音字出错时先检查 G2PW 是否启用。
- 对孤立语气词、很短的尾词或发音含混的句子，可改变断句后再生成。每次合成存在随机差异。
- 本轮只验证过中文。英文、日文和中外文混排可能需要额外依赖，也可能出现错读或漏读。

参见 [HTTP API](API.md)、[R3.1 新句复测](R31.md)、[R3 训练与测试](R3.md) 和 [R2 测试记录](R2.md)。
