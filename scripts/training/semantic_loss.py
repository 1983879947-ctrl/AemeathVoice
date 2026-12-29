"""Masked loss for GPT-SoVITS right-padded batches, including exactly one EOS per sequence."""
import torch
import torch.nn.functional as F


def aligned_logits(model, phones, phone_lengths, codes, code_lengths, bert):
    """Compute the last real phoneme and autoregressive audio logits for each example."""
    batch, nx = phones.shape
    ny = codes.shape[1]
    device = phones.device
    mask_x = torch.arange(nx, device=device)[None, :] >= phone_lengths[:, None]
    mask_y = torch.arange(ny, device=device)[None, :] >= code_lengths[:, None]
    sx = model.ar_text_embedding(phones)
    sx = model.ar_text_position(sx + model.bert_proj(bert.transpose(1, 2)))
    padded = codes.masked_fill(mask_y, model.EOS)
    sy = model.ar_audio_position(model.ar_audio_embedding(padded))
    # All text queries see the valid text only. Audio queries also see preceding audio and themselves.
    length = nx + ny
    block = torch.ones((length, length), device=device, dtype=torch.bool).triu(1)
    block[:, :nx] = False
    pad = torch.cat((mask_x, mask_y), 1)
    block = (block[None] | pad[:, None, :]).repeat_interleave(model.num_head, dim=0)
    bias = torch.zeros_like(block, dtype=sx.dtype).masked_fill_(block, float("-inf"))
    hidden, _ = model.h((torch.cat((sx, sy), dim=1), None), mask=bias)
    first = hidden[torch.arange(batch, device=device), phone_lengths - 1]
    pred = model.ar_predict_layer(torch.cat((first[:, None], hidden[:, nx:]), 1))
    target = F.pad(padded, (0, 1), value=model.EOS)
    target = target.masked_fill(torch.arange(ny+1, device=device)[None, :] > code_lengths[:, None], -100)
    return pred, target


def token_loss(model, batch, reduction="sum"):
    logits, target = aligned_logits(model, *batch)
    return F.cross_entropy(logits.transpose(1, 2), target, ignore_index=-100, reduction=reduction)
