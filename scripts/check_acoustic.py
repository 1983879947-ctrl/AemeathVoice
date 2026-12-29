"""Deterministic tests of the adaptive decoder and optional waveform reconstruction."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "AemeathVoice_Portable/gpt_sovits"))
from aemeath_profiles import select_profile
from aemeath_refiner import smooth_mask, load_correction
from aemeath_vocoder import available, location, _blocks


class AcousticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.voice = select_profile(ROOT / "models", "r32")

    def load(self, **opts):
        v = self.voice
        return load_correction(
            v.refiner, v.refiner_sha256, {**v.correction, **opts}, "cpu"
        )

    def test_checks(self):
        with self.assertRaises(ValueError):
            load_correction(self.voice.refiner, "0" * 64, self.voice.correction, "cpu")
        for vals in (
            {"mode": "other"},
            {"amount": -3},
            {"base": 4.0},
            {"amount": float("nan")},
            {"base": True},
        ):
            with self.assertRaises(ValueError):
                self.load(**vals)

    def test_preserves_rng_and_length(self):
        state = torch.get_rng_state()
        core = self.load()
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

        def decode(z, g):
            return z.mean(1, keepdim=True).repeat_interleave(640, -1)

        z = torch.linspace(-0.65, 0.65, 192 * 50).reshape(1, 192, 50)
        old = z.clone()
        actual = core.render(decode, z, None)
        self.assertEqual(tuple(actual.shape), (1, 1, 32000))
        self.assertTrue(torch.isfinite(actual).all())
        self.assertFalse(torch.equal(actual, decode(z, None)))
        self.assertTrue(torch.equal(actual, core.render(decode, z, None)))
        self.assertTrue(torch.equal(z, old))

    def test_very_short(self):
        def decode(z, g):
            return z[:, 0:1, :].repeat_interleave(640, -1)

        z = torch.ones(1, 192, 9)
        self.assertTrue(
            torch.equal(decode(z, None), self.load().render(decode, z, None))
        )
        with self.assertRaises(ValueError):
            self.load().render(decode, z.expand(2, -1, -1), None)

    def test_mask(self):
        x = np.zeros(640 * 80, np.float32)
        self.assertTrue(np.allclose(smooth_mask(x, 80, 0.14, 1.58), 0.14))
        t = np.arange(640 * 60) / 32000
        x[6400:-6400] = 0.2 * np.sin(2 * np.pi * t * 261.0)
        curve = smooth_mask(x, 80, 0.14, 1.58)
        self.assertEqual(curve.shape, (80,))
        self.assertTrue(np.isfinite(curve).all())
        self.assertTrue(0.14 <= float(curve.min()) and float(curve.max()) <= 1.58)
        self.assertGreater(curve[45], curve[0])

    def test_vocoder_optional(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict("os.environ", {"AEMEATH_VOCODER_DIR": d}),
        ):
            self.assertEqual(location(ROOT), Path(d).resolve())
            self.assertFalse(available(ROOT))
            (Path(d) / "config.json").write_bytes(b"bad")
            self.assertFalse(available(ROOT))

    def test_block_partition(self):
        def net(v):
            return v[:, :1, :].repeat_interleave(256, -1)

        for frames in (10, 519, 520, 521, 767, 768, 769, 1025, 4096):
            x = torch.arange(frames)[None, None]
            y = _blocks(net, x)
            self.assertTrue(torch.equal(y, net(x)[:, 0]))


if __name__ == "__main__":
    unittest.main()
