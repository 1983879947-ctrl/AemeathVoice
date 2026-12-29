"""Check that right-padded training and single-item training agree on all real tokens.

Runs on CPU with the repository's R2 GPT checkpoint. No training data is needed.
"""
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from semantic_loss import aligned_logits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AemeathVoice_Portable" / "gpt_sovits"))
from AR.models.t2s_lightning_module import Text2SemanticLightningModule


def main():
    torch.manual_seed(181)
    torch.set_num_threads(3)
    raw = torch.load(
        ROOT / "models/r2/aemeathR2-e4.ckpt", map_location="cpu", weights_only=True
    )
    net = Text2SemanticLightningModule(raw["config"], "", is_train=False)
    net.load_state_dict(raw["weight"], strict=True)
    model = net.model.eval()
    nx = torch.tensor([17, 43, 79])
    ny = torch.tensor([73, 177, 220])
    phones = torch.randint(0, 300, (3, int(nx.max())))
    codes = torch.randint(0, model.EOS, (3, int(ny.max())))
    bert = torch.randn(3, 1024, int(nx.max()))
    # Keep random values in padding. Predictions must be independent of them.
    with torch.no_grad():
        out, target = aligned_logits(model, phones, nx, codes, ny, bert)
        torch.testing.assert_close((target != -100).sum(1), ny + 1)
        torch.testing.assert_close((target == model.EOS).sum(1), torch.ones_like(ny))
        for i, (n, k) in enumerate(zip(nx.tolist(), ny.tolist())):
            alone = (
                phones[i:i+1, :n],
                nx[i:i+1],
                codes[i:i+1, :k],
                ny[i:i+1],
                bert[i:i+1, :, :n],
            )
            single, labels = aligned_logits(model, *alone)
            torch.testing.assert_close(target[i, :k+1], labels[0])
            torch.testing.assert_close(out[i, :k+1], single[0], rtol=1e-4, atol=2e-4)
            expected, _ = model.forward_old(*alone)
            actual = F.cross_entropy(out[i], target[i], reduction="sum")
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-4)

    # No gradient should originate from a prompt padding position.
    model.requires_grad_(False)
    bert.requires_grad_(True)
    out, target = aligned_logits(model, phones, nx, codes, ny, bert)
    F.cross_entropy(out.transpose(1, 2), target).backward()
    for i, n in enumerate(nx.tolist()):
        assert bert.grad[i, :, :n].abs().sum() > 0
        assert torch.count_nonzero(bert.grad[i, :, n:]) == 0
    print("OK: 3 lengths, 473 valid targets, one EOS per item, zero padding gradients")


if __name__ == "__main__":
    main()
