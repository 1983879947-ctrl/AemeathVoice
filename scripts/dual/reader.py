"""Construct frozen CV3 inference networks. Every parameter must be present on disk."""

import functools
import random
import types

import numpy as np
import torch

PROMPT = "You are a helpful assistant.<|endofprompt|>"


def seed(n):
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)
    torch.cuda.manual_seed_all(n)


def loaded(folder, net, name, device, typ):
    state = torch.load(
        folder / (name + ".pt"), map_location="cpu", weights_only=True, mmap=True
    )
    if name == "hift":
        state = {k.removeprefix("generator."): v for k, v in state.items()}
    net.load_state_dict(state, strict=True, assign=True)
    if any(x.is_meta for x in net.buffers()):
        raise ValueError("声学模型含未初始化的缓冲区")
    return net.to(device=device, dtype=typ).eval().requires_grad_(False)


def hift(folder, device="cuda", typ=torch.float32):
    from cosyvoice.hifigan.f0_predictor import CausalConvRNNF0Predictor
    from cosyvoice.hifigan.generator import CausalHiFTGenerator

    h = CausalHiFTGenerator(
        in_channels=80,
        base_channels=512,
        nb_harmonics=8,
        sampling_rate=24000,
        nsf_alpha=0.1,
        nsf_sigma=0.003,
        nsf_voiced_threshold=10,
        upsample_rates=[8, 5, 3],
        upsample_kernel_sizes=[16, 11, 7],
        istft_params=dict(n_fft=16, hop_len=4),
        resblock_kernel_sizes=[3, 7, 11],
        resblock_dilation_sizes=[[1, 3, 5] for _ in range(3)],
        source_resblock_kernel_sizes=[7, 7, 11],
        source_resblock_dilation_sizes=[[1, 3, 5] for _ in range(3)],
        lrelu_slope=0.1,
        audio_limit=0.99,
        conv_pre_look_right=4,
        f0_predictor=CausalConvRNNF0Predictor(
            num_class=1, in_channels=80, cond_channels=512
        ),
    )
    return loaded(folder, h, "hift", device, typ)


def flow(folder, device="cuda", typ=torch.float32):
    from cosyvoice.flow.flow import CausalMaskedDiffWithDiT
    from cosyvoice.flow.flow_matching import CausalConditionalCFM
    from cosyvoice.flow.DiT.dit import DiT
    from cosyvoice.transformer.upsample_encoder import PreLookaheadLayer
    from omegaconf import DictConfig

    m = CausalMaskedDiffWithDiT(
        input_size=80,
        output_size=80,
        spk_embed_dim=192,
        output_type="mel",
        vocab_size=6561,
        input_frame_rate=25,
        only_mask_loss=True,
        token_mel_ratio=2,
        pre_lookahead_len=3,
        pre_lookahead_layer=PreLookaheadLayer(
            in_channels=80, channels=1024, pre_lookahead_len=3
        ),
        decoder=CausalConditionalCFM(
            in_channels=240,
            n_spks=1,
            spk_emb_dim=80,
            cfm_params=DictConfig(
                dict(
                    sigma_min=1e-6,
                    solver="euler",
                    t_scheduler="cosine",
                    training_cfg_rate=0.2,
                    inference_cfg_rate=0.7,
                    reg_loss_type="l1",
                )
            ),
            estimator=DiT(
                dim=1024,
                depth=22,
                heads=16,
                dim_head=64,
                ff_mult=2,
                mel_dim=80,
                mu_dim=80,
                spk_dim=80,
                out_channels=80,
                static_chunk_size=50,
                num_decoding_left_chunks=-1,
            ),
        ),
    )
    return loaded(folder, m, "flow", device, typ)


def llm(folder, blank, device="cuda", typ=torch.bfloat16):
    from cosyvoice.llm.llm import Qwen2Encoder, CosyVoice3LM
    from cosyvoice.utils.common import ras_sampling
    from transformers import Qwen2ForCausalLM, Qwen2Config

    q = Qwen2Encoder.__new__(Qwen2Encoder)
    torch.nn.Module.__init__(q)
    cfg = Qwen2Config.from_pretrained(str(blank), local_files_only=True)
    cfg._attn_implementation = "sdpa"
    q.model = Qwen2ForCausalLM(cfg)
    model = CosyVoice3LM(
        llm_input_size=896,
        llm_output_size=896,
        speech_token_size=6561,
        length_normalized_loss=True,
        lsm_weight=0.0,
        mix_ratio=[5, 15],
        llm=q,
        sampling=functools.partial(
            ras_sampling, top_p=0.8, top_k=25, win_size=10, tau_r=0.1
        ),
    )
    return loaded(folder, model, "llm", device, typ)


def forward_step(self, xs, masks, cache=None):
    if len(xs) != 1:
        raise ValueError("请逐句合成")
    out = self.model.model(
        inputs_embeds=xs,
        attention_mask=None,
        return_dict=True,
        use_cache=True,
        past_key_values=cache,
    )
    return out.last_hidden_state, out.past_key_values


def patch(lm):
    lm.llm.forward_one_step = types.MethodType(forward_step, lm.llm)
    return lm


def minimum_length(lm):
    # CV3 has a block of stop IDs after the speech vocabulary. Mask the complete block
    # while the target is still shorter than the decoder's minimum length.
    def sample(net, weighted_scores, decoded_tokens, sampling, ignore_eos=True):
        if ignore_eos:
            weighted_scores[net.speech_token_size :] = -float("inf")
        return net.sampling(weighted_scores, decoded_tokens, sampling)

    lm.sampling_ids = types.MethodType(sample, lm)
    return lm


def identifiers(values):
    return torch.as_tensor(values, device="cuda", dtype=torch.int32).reshape(1, -1)


def length(x):
    return torch.tensor([x.size(1)], dtype=torch.int32, device=x.device)


class Reader:
    """One utterance at a time. No network calls and no external reference audio."""

    def __init__(self, cache, tokenizer_folder, ref, transcript, accelerated):
        from cosyvoice.tokenizer.tokenizer import get_qwen_tokenizer
        from .fast import install

        seed(1986)
        folder = cache / "cv3"
        self.hift = hift(folder)
        self.flow = flow(folder)
        self.lm = minimum_length(patch(llm(folder, tokenizer_folder)))
        if accelerated:
            install(self.lm)
        self.tokenizer = get_qwen_tokenizer(str(tokenizer_folder), True, "cosyvoice3")
        self.codes = identifiers(ref["codes"])
        self.prompts = {}
        self.add_prompt("301", transcript, ref["codes"])
        self.mel = ref["mel"].unsqueeze(0).cuda()
        self.speaker = ref["speaker"][None].cuda()

    def add_prompt(self, name, transcript, codes):
        text = identifiers(self.tokenizer.encode(PROMPT + transcript))
        if int(text.eq(151646).sum()) != 1 or name in self.prompts:
            raise ValueError("参考文本或名称无效")
        self.prompts[name] = text, identifiers(codes)

    def tokens(self, text, current, reading="301"):
        if reading not in self.prompts:
            raise ValueError("无效的朗读参考")
        seed(current)
        ids = identifiers(self.tokenizer.encode(text))
        if ids.numel() == 0 or ids.numel() > 128 or ids.eq(151646).any():
            raise ValueError("朗读文本含特殊标记或长度超出范围")
        prompt, speech = self.prompts[reading]
        output = self.lm.inference(
            ids,
            length(ids),
            prompt,
            length(prompt),
            speech,
            length(speech),
            torch.empty(1, 0, device="cuda"),
            sampling=25,
        )
        result = []
        for token in output:
            value = int(token)
            if value < 0 or value >= 6561 or len(result) >= 600:
                return []
            result.append(value)
        return result

    def audio(self, tokens, current):
        # Run CV3 with its training-time convolution setting, then restore
        # full precision for HuBERT and the second-stage decoder.
        previous = torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cudnn.allow_tf32 = True
            return self._audio(tokens, current)
        finally:
            torch.backends.cudnn.allow_tf32 = previous

    def _audio(self, tokens, current):
        seed((current + 987) % 2**32)
        ids = identifiers(tokens)
        features, _ = self.flow.inference(
            ids,
            length(ids),
            self.codes,
            length(self.codes),
            self.mel,
            length(self.mel),
            self.speaker,
            False,
            True,
        )
        if not features.isfinite().all():
            raise RuntimeError("朗读模型输出异常")
        seed((current + 1000) % 2**32)
        out, _ = self.hift.inference(speech_feat=features, finalize=True)
        return out.squeeze().float().cpu().numpy()
