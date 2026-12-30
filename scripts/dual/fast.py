"""CUDA-graph incremental decoding for the local unpadded CV3 pilot (Qwen2-0.5B).
The first pass always uses the reference model. No assumption of zero prompt length.
"""

import torch
from torch.nn import functional as NF
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb


class SpeechStep:
    def __init__(self, lm, maxlen=1280):
        self.net = lm.llm.model.model
        cfg = self.net.config
        if (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size) != (
            14,
            2,
            896,
        ):
            raise ValueError("模型结构与加速缓存不匹配")
        if cfg.use_sliding_window or self.net.training:
            raise ValueError("加速仅适用于无滑窗的推理网络")
        self.maxlen = maxlen
        device = self.net.embed_tokens.weight.device
        dtype = self.net.embed_tokens.weight.dtype
        self.k = torch.zeros(
            (len(self.net.layers), 1, 2, maxlen, 64), dtype=dtype, device=device
        )
        self.v = torch.zeros_like(self.k)
        self.x = torch.zeros(1, 1, 896, dtype=dtype, device=device)
        self.index = torch.zeros(1, dtype=torch.long, device=device)
        self.positions = torch.arange(maxlen, dtype=torch.long, device=device)
        self.cos, self.sin = self.net.rotary_emb(self.x, self.positions.view(1, -1))
        self.graph = None
        self.output = None
        self.cursor = 0
        self.overflow = 0

    def step(self):
        x = self.x
        idx = self.index
        cos = self.cos.index_select(1, idx)
        sin = self.sin.index_select(1, idx)
        allowed = (self.positions <= idx).reshape(1, 1, 1, -1)
        for i, layer in enumerate(self.net.layers):
            att = layer.self_attn
            h = layer.input_layernorm(x)
            q = att.q_proj(h).view(1, 14, 1, 64)
            k = att.k_proj(h).view(1, 2, 1, 64)
            v = att.v_proj(h).view(1, 2, 1, 64)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            self.k[i].index_copy_(2, idx, k)
            self.v[i].index_copy_(2, idx, v)
            # Consecutive groups of seven query heads share the same K and V.
            h = NF.scaled_dot_product_attention(
                q.view(1, 2, 7, 64), self.k[i], self.v[i], attn_mask=allowed
            )
            x = x + att.o_proj(h.reshape(1, 1, 896))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        self.index.add_(1)
        return self.net.norm(x)

    @torch.inference_mode()
    def capture(self):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for i in range(3):
                self.step()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            self.output = self.step()
        self.graph = graph
        self.cursor = 0
        self.index.zero_()
        self.k.zero_()
        self.v.zero_()

    @torch.inference_mode()
    def __call__(self, xs, masks=None, cache=None):
        if cache is None:
            if xs.size(0) != 1 or xs.size(1) >= self.maxlen:
                raise ValueError("输入长度超过缓存限制")
            out = self.net(
                inputs_embeds=xs, attention_mask=None, return_dict=True, use_cache=True
            )
            self.cursor = xs.shape[1]
            self.index.fill_(self.cursor)
            for j, layer in enumerate(out.past_key_values.layers):
                self.k[j, :, :, : self.cursor].copy_(layer.keys)
                self.v[j, :, :, : self.cursor].copy_(layer.values)
            return out.last_hidden_state, self
        if cache is not self or tuple(xs.shape) != (1, 1, 896):
            raise ValueError("解码缓存与输入不一致")
        if self.cursor >= self.maxlen:
            self.overflow += 1
            raise ValueError("Speech sample exceeds this pilot graph context")
        self.x.copy_(xs)
        self.graph.replay()
        self.cursor += 1
        # Most callers only need a single view. Do not keep it after the next step.
        return self.output, self


def install(lm, maxlen=1280):
    runner = SpeechStep(lm, maxlen)
    runner.capture()
    lm.llm.forward_one_step = runner
    return runner
