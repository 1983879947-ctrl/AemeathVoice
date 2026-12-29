"""Optional local Mandarin CTC check. Runs on CPU. No model downloads or audio logging."""
import hashlib
from pathlib import Path
import re
import unicodedata

import numpy as np
from scipy.signal import resample_poly
from scipy.special import logsumexp

WEIGHTS = {
    "model.int8.onnx": "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
    "camp.onnx": "e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25",
    "tokens.txt": "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
}


def check_files(path):
    for name, digest in WEIGHTS.items():
        with (path / name).open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != digest:
                raise ValueError(f"校对模型文件校验失败 {name}")


def syllables(text):
    from pypinyin import lazy_pinyin
    text = unicodedata.normalize("NFKC", text).replace("著", "着")
    if re.search(r"[0-9]", text):
        import cn2an
        try:
            text = cn2an.transform(text, "an2cn")
        except (ValueError, IndexError):
            text = text.translate(str.maketrans("0123456789", "零一二三四五六七八九"))
    return tuple(lazy_pinyin("".join(re.findall("[一-鿿]", text))))


def distance(a, b):
    # In a tie, keep a substitution in preference to falsely reporting an omission.
    prev = [(j, 0, j) for j in range(len(b) + 1)]
    for i, x in enumerate(a, 1):
        cur = [(i, i, 0)]
        for j, y in enumerate(b, 1):
            e, d, ins = prev[j - 1]
            left, up = cur[-1], prev[j]
            cur.append(min(
                (e + (x != y), d, ins),
                (left[0] + 1, left[1], left[2] + 1),
                (up[0] + 1, up[1] + 1, up[2]),
            ))
        prev = cur
    return prev[-1]


class Readback:
    def __init__(self, path, threads=2):
        import onnxruntime as ort
        from opencc import OpenCC

        self.convert = OpenCC("t2s").convert
        path = Path(path)
        check_files(path)
        config = ort.SessionOptions()
        config.intra_op_num_threads = threads
        config.inter_op_num_threads = 1
        config.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(path / "model.int8.onnx"), sess_options=config, providers=["CPUExecutionProvider"]
        )
        self.words = {}
        for line in (path / "tokens.txt").read_text("utf8").splitlines():
            tok, idx = line.rsplit(" ", 1)
            self.words[int(idx)] = tok
        meta = self.session.get_modelmeta().custom_metadata_map
        self.neg = np.fromstring(meta["neg_mean"], sep=",", dtype=np.float32)
        self.scale = np.fromstring(meta["inv_stddev"], sep=",", dtype=np.float32)
        self.window = int(meta["lfr_window_size"])
        self.shift = int(meta["lfr_window_shift"])
        self.language = np.array([int(meta["lang_zh"])], dtype=np.int32)
        self.format = np.array([int(meta["without_itn"])], dtype=np.int32)
        if self.neg.size != 80 * self.window or self.scale.size != self.neg.size:
            raise ValueError("校对模型特征维度无效")

    def features(self, wave, rate=32000):
        import torch
        from torchaudio.compliance.kaldi import fbank

        x = np.asarray(wave, dtype=np.float32)
        if x.ndim != 1 or not np.isfinite(x).all() or len(x) < rate // 10:
            raise ValueError("校对音频过短或无效")
        x = resample_poly(x, 16000, rate).astype(np.float32) * 32768
        fb = fbank(
            torch.from_numpy(x)[None], num_mel_bins=80, sample_frequency=16000,
            dither=0., window_type="hamming", snip_edges=True,
        ).numpy()
        frames = np.arange(0, len(fb), self.shift)[:, None]
        index = frames + np.arange(self.window) - self.window // 2
        raw = fb[index.clip(0, len(fb) - 1)].reshape(len(frames), -1)
        return ((raw + self.neg) * self.scale)[None].astype(np.float32)

    def recognize(self, wave, rate=32000):
        x = self.features(wave, rate)
        out = self.session.run(None, {
            "x": x, "x_length": np.array([x.shape[1]], dtype=np.int32),
            "language": self.language, "text_norm": self.format,
        })[0][0]
        codes = out.argmax(-1)
        confidence = out.max(-1) - logsumexp(out, axis=-1)
        text, scores = [], []
        for idx, cur in enumerate(codes):
            if cur == 0 or (idx and codes[idx - 1] == cur):
                continue
            word = self.words[int(cur)]
            if word.startswith("<"):
                continue
            text.append(word.replace("▁", " "))
            scores.append(float(confidence[idx]))
        return self.convert("".join(text).strip()), scores

    def evaluate(self, target, wave, rate=32000):
        text, scores = self.recognize(wave, rate)
        a = syllables(self.convert(target))
        b = syllables(text)
        e, d, ins = distance(a, b)
        return {"asr": text, "edits": e, "delete": d, "insert": ins, "len": len(a),
                "conf": float(np.mean(scores)) if scores else -12.,
                "conf10": float(np.quantile(scores, .1)) if scores else -12.}
