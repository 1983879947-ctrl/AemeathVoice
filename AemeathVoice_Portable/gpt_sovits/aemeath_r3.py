"""Mandarin R3 inference with an offline speaker profile and supervised draft checks."""
import hashlib
from pathlib import Path
import secrets

import numpy as np
import soundfile as sf
import torch

from aemeath_stability import PRESETS, apply_stability

from aemeath_quality import (
    InvalidPrediction,
    checked_prediction,
    join_32k,
    level_32k,
    split_mandarin,
)


def attach_profile(network, profile):
    """Keep only tensors needed for inference. No speaker encoder is needed at run time."""
    if not network.is_v2pro or profile.get("version") != 1:
        raise ValueError("R3 音色配置或声学模型版本不兼容")
    param = next(network.parameters())
    for key, width in (("style", network.sv_emb.out_features), ("voice", network.sv_emb.in_features)):
        expected = (1, width, 1) if key == "style" else (1, width)
        value = profile[key]
        if value.shape != expected or not torch.isfinite(value).all():
            raise ValueError(f"R3 {key} 音色数据无效")
        network.register_buffer("aemeath_" + key, value.to(param), persistent=False)
    network.aemeath_profile = {k: v for k, v in profile.items() if k not in ("style", "voice")}


def _frontend(runtime, text, language, target=False):
    phones, counts, normalized = runtime.clean_text(text, language, "v2")
    if target and len(phones) < 6:
        phones, counts, normalized = runtime.clean_text("。" + text, language, "v2")
    ids = runtime.cleaned_text_to_sequence(phones, "v2")
    if not ids:
        raise ValueError("文本中没有可合成的音素")
    feature = runtime.get_bert_feature(normalized, counts).to(runtime.device)
    return ids, feature


def _reference(runtime, path, transcript, language, delivery=None):
    import librosa
    from module.mel_processing import spectrogram_torch

    net = runtime.vq_model
    cfg = net.aemeath_profile
    x, rate = sf.read(path, dtype="float32")
    if x.ndim == 2:
        x = x.mean(axis=1)
    if not len(x) or not np.isfinite(x).all() or abs(x).max() < 1e-5:
        raise ValueError("参考音频为空、静音或无效")
    known = (len(x) <= rate * 12 and
             hashlib.sha256(Path(path).read_bytes()).hexdigest() == cfg["reference_sha256"])
    if delivery is not None and (not known or language != "zh"):
        raise ValueError("预设语气需要模型随附的默认中文参考音频")
    # Never modify profile state. A custom prompt applies only to this invocation.
    prompt_codes = cfg.get("prompt_codes")
    if delivery is not None:
        transcript = delivery["text"]
        prompt_codes = delivery["codes"]
    ph, bert = _frontend(runtime, transcript, language)
    if known and prompt_codes:
        codes = torch.tensor([prompt_codes], dtype=torch.long, device=runtime.device)
    else:
        wave = librosa.resample(x, orig_sr=rate, target_sr=16000)
        pad = round(16000 * cfg["prompt_silence"])
        data = torch.from_numpy(np.pad(wave, (0, pad))).to(runtime.device, dtype=runtime.dtype)
        ssl = runtime.ssl_model(data).transpose(1, 2)
        codes = net.extract_latent(ssl.to(net.aemeath_style))[0, 0].long()[None]

    if known:
        style = net.aemeath_style
    else:
        # A custom reference supplies prosody. Reuse the trained voice identity.
        data = librosa.resample(x, orig_sr=rate, target_sr=32000)
        wave32 = torch.from_numpy(data[None]).to(net.aemeath_style)
        spec = spectrogram_torch(wave32, 2048, 32000, 640, 2048, center=False)
        mask = spec.new_ones((1, 1, spec.size(2)))
        style = net.ref_enc(spec[:, :704] * mask, mask)
        style = net.prelu(style + net.sv_emb(net.aemeath_voice).unsqueeze(-1))
    return ph, bert, codes, style


@torch.no_grad()
def synthesize(runtime, ref_wav_path, prompt_text, prompt_language, text, text_language,
               top_k=None, top_p=None, temperature=None, seed=-1, drafts=1, audit=None, stability=None,
               delivery=None, delivery_status=None):
    """Retry the entire request with the default prompt if an optional delivery fails."""
    initial = secrets.randbelow(2 ** 32) if seed is None or seed < 0 else seed

    def attempt(preset):
        # Discard incomplete reviews from a failed multi-clause request.
        reviews = [] if audit is not None else None
        result = _synthesize(runtime, ref_wav_path, prompt_text, prompt_language, text, text_language,
                             top_k, top_p, temperature, initial, drafts, reviews, stability, preset)
        if audit is not None:
            audit.extend(reviews)
        return result

    if delivery_status is not None:
        delivery_status["fallback"] = False
    try:
        return attempt(delivery)
    except InvalidPrediction:
        if delivery is None:
            raise
    # Drop the exception and any retained tensors before running the retry.
    result = attempt(None)
    if delivery_status is not None:
        delivery_status["fallback"] = True
    return result


def _synthesize(runtime, ref_wav_path, prompt_text, prompt_language, text, text_language,
                top_k, top_p, temperature, initial, drafts, audit, stability, delivery):
    net = runtime.vq_model
    cfg = net.aemeath_profile
    language = runtime.dict_language[text_language]
    if delivery is not None and language != "zh":
        raise ValueError("预设语气仅支持中文")
    if stability is None:
        stability = cfg.get("stability", "off") if language == "zh" else "off"
    if stability != "off" and (language != "zh" or stability not in PRESETS):
        raise ValueError("音高稳定仅支持 R3 中文，请选择 off、light、balanced 或 strong")
    if drafts not in (1, 2, 3, 4):
        raise ValueError("候选次数应为 1 至 4")
    if drafts > 1:
        if language != "zh":
            raise ValueError("择优模式目前只支持中文")
        from aemeath_review import choose, reviewer
        examine = reviewer().measure
    correction = getattr(net, "aemeath_correction", None) if language == "zh" and stability != "off" else None
    chunks = split_mandarin(text) if language == "zh" else [text.strip()]
    ref_ph, ref_bert, prompt, style = _reference(
        runtime, ref_wav_path, prompt_text, runtime.dict_language[prompt_language], delivery
    )
    device = runtime.device
    rendered = []
    for index, chunk in enumerate(chunks):
        ph, features = _frontend(runtime, chunk, language, target=True)
        ids = torch.tensor([ref_ph + ph], dtype=torch.long, device=device)
        lengths = torch.tensor([ids.size(1)], device=device)
        bert = torch.cat((ref_bert, features), dim=1).unsqueeze(0)

        def predict(current, attempt):
            runtime.set_seed(current)
            predicted, count = runtime.t2s_model.model.infer_panel(
                ids, lengths, prompt, bert,
                top_k=cfg["top_k"] if top_k is None else top_k,
                top_p=cfg["top_p"] if top_p is None else top_p,
                temperature=cfg["temperature"] if temperature is None else temperature,
                repetition_penalty=cfg["repetition_penalty"] if not attempt else 1.35,
                early_stop_num=600,
                abort_run=16,
            )
            return predicted[0, -count:].tolist() if count > 0 else []

        def generate(number):
            start = (initial + index + 104729 * number) % (2 ** 32)
            codes, chosen = checked_prediction(predict, len(ph), start, mandarin=language == "zh")
            runtime.set_seed((chosen + 100) % (2 ** 32))
            raw = net.decode(
                torch.tensor([[codes]], dtype=torch.long, device=device),
                torch.tensor([ph], dtype=torch.long, device=device),
                refer=None, style_embedding=style, noise_scale=cfg["noise_scale"],
                **({"correction": correction} if correction is not None else {}),
            )[0, 0].float().cpu().numpy()
            return level_32k(apply_stability(raw, stability)), chosen

        if drafts == 1:
            waveform, _ = generate(0)
        else:
            waveform = choose(chunk, generate, drafts, examine, audit)
        rendered.append((chunk, waveform))
    return [(32000, join_32k(rendered))]
