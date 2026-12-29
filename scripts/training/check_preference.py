"""Run with Python and PyTorch. No checkpoints or recordings needed."""
import math
import unittest

import torch
import torch.nn.functional as F

from preference_loss import preference_loss, sequence_scores


class PreferenceChecks(unittest.TestCase):
    def test_masked_scoring(self):
        torch.manual_seed(983)
        logits = torch.randn(3, 25, 11, requires_grad=True)
        targets = torch.randint(0, 10, (3, 25))
        lengths = torch.tensor([24, 15, 5])
        prefix = torch.tensor([4, 9, 3])
        for row, length in enumerate(lengths):
            targets[row, length] = 10
            targets[row, length + 1:] = -100
        scores = sequence_scores(logits, targets, lengths, prefix)
        for row, (first, last) in enumerate(zip(prefix.tolist(), lengths.tolist())):
            ce = F.cross_entropy(logits[row, first:last+1], targets[row, first:last+1], reduction="none")
            w = torch.tensor([1.0 + 0.55 * (last-i <= 8) + 0.18 * (i-first <= 6)
                              for i in range(first, last+1)])
            torch.testing.assert_close(scores[row], -(ce * w).sum() / w.sum())
        scores.sum().backward()
        for row, (first, last) in enumerate(zip(prefix.tolist(), lengths.tolist())):
            grad = logits.grad[row].abs().sum(1)
            self.assertEqual(grad[:first].sum(), 0)
            self.assertEqual(grad[last+1:].sum(), 0)
            self.assertTrue((grad[first:last+1] > 0).all())

    def test_direction(self):
        values = torch.tensor([[-2.0, -3.0, -2.5], [-1.4, -1.2, -2.1]], requires_grad=True)
        frozen = values.detach().clone().requires_grad_(True)
        loss, stats = preference_loss(values, frozen)
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        self.assertFalse(stats.requires_grad)
        loss.backward()
        self.assertIsNone(frozen.grad)
        self.assertTrue((values.grad[:, [0, 2]] < 0).all())
        self.assertTrue((values.grad[:, 1] > 0).all())
        updated, _ = preference_loss(values.detach() - 0.01 * values.grad, frozen)
        self.assertLess(updated.item(), loss.item())

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            preference_loss(torch.zeros(4, 2), torch.zeros(4, 2))


if __name__ == "__main__":
    unittest.main()
