"""Run on CPU with PyTorch. No recording, model download or GPU is needed."""
import math
import unittest

import torch

from pitch_direction import Inflection, colour, local_pitch


class PitchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(819)
        torch.set_num_threads(2)

    def test_zero_and_bound(self):
        net = Inflection(8, 6)
        with torch.no_grad():
            net.global_axis.normal_()
        z = torch.randn(2, 8, 33)
        self.assertTrue(torch.equal(z, net(z, torch.zeros(2, 1, 33))))
        self.assertLess(float((net(z, torch.full((2, 1, 33), 4.)) - z).abs().max().detach()), .760)

    def test_control_on_periodic_signal(self):
        t = torch.arange(640 * 24) / 32000.
        def tone(hz):
            return .08 * torch.sin(2 * math.pi * hz * t)[None, :]
        base = tone(239.)
        changed = tone(239. * 2 ** (1.3 / 12)).requires_grad_()
        target = torch.full((1, 1, 24), 1.3)
        a, before = local_pitch(base, base, target)
        b, after = local_pitch(changed, base, target)
        self.assertGreater(float(before[1]), 1.2)
        self.assertLess(float(after[1]), .18)
        self.assertLess(float(b[0].detach()), float(a[0]))
        b.sum().backward()
        self.assertTrue(torch.isfinite(changed.grad).all())

    def test_silence_has_no_pitch_target(self):
        x = torch.zeros(2, 640 * 14, requires_grad=True)
        losses, stats = local_pitch(x, x.detach(), torch.ones(2, 1, 14))
        self.assertTrue(torch.equal(stats, torch.zeros(4)))
        self.assertTrue(torch.equal(losses, torch.zeros(4)))
        losses.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_spectrum_and_misalignment(self):
        x = torch.randn(1, 640 * 14) * .07
        filters = torch.rand(36, 513)
        self.assertLess(float(colour(x, x, filters).max()), .00001)
        self.assertGreater(float(colour(x * .6, x, filters)[-1]), .3)
        with self.assertRaises(ValueError):
            local_pitch(x, x, torch.zeros(1, 1, 15))


if __name__ == "__main__":
    unittest.main()
