"""Masked, length-normalized semantic preference loss for prompted speech.

Use aligned_logits from semantic_loss.py, with three consecutive sequences per item.
The reference scores come from a frozen copy of the initial semantic model.
"""
import torch
import torch.nn.functional as F


def sequence_scores(logits, labels, lengths, prefix, weighted=True):
    """Score the response plus one EOS. lengths includes the prefix and excludes EOS."""
    positions = torch.arange(labels.shape[1], device=labels.device)[None, :]
    active = (positions >= prefix[:, None]) & (labels != -100)
    target = labels.masked_fill(~active, -100)
    ce = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
    weights = active.float()
    if weighted:
        near_end = lengths[:, None] - positions <= 8
        near_start = positions <= prefix[:, None] + 6
        weights = weights * (1.0 + 0.55 * near_end + 0.18 * near_start)
    return -(ce * weights).sum(1) / weights.sum(1).clamp_min(1.0)


def preference_loss(scores, reference, beta=8.0, anchor=0.8, sft=0.12):
    """Columns are preferred, rejected, recording. Return loss and detached diagnostics."""
    if scores.ndim != 2 or scores.size(1) != 3 or scores.shape != reference.shape:
        raise ValueError("Expected matching [batch, 3] score tensors")
    preferred, rejected, real = (scores - reference.detach()).unbind(1)
    margin = (preferred - rejected) * beta
    penalty = F.softplus(-margin)
    loss = penalty - anchor * real - sft * preferred
    stats = torch.stack([penalty, margin, (margin > 0).float(),
                         preferred, rejected, real, scores[:, 2]], 1)
    return loss.mean(), stats.detach()
