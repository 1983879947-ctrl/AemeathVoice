"""Validate the decoder patch with the published tensors. No GPU or HTTP calls."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch
from importlib import import_module

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "AemeathVoice_Portable/gpt_sovits"))
decoder_module = import_module("aemeath_decoder")
apply_decoder = decoder_module.apply_decoder
_check_file = decoder_module._check_file
select_profile = import_module("aemeath_profiles").select_profile


class DecoderTests(unittest.TestCase):
    def setUp(self):
        self.profile = select_profile(ROOT / "models", "r33")
        self.weights = load_file(str(self.profile.decoder), device="cpu")
        self.params = {k: torch.zeros_like(v) for k, v in self.weights.items()}
        self.params["conv_pre.weight"] = torch.ones(5, 8)
        self.dec = SimpleNamespace(named_parameters=lambda: iter(self.params.items()))

    def apply(self, profile):
        # This test covers tensor application without requiring the large LFS weights.
        # Real base and shared-model hashes are also checked by verify_models.py.
        def only_patch(path, digest, limit):
            if path != self.profile.sovits:
                _check_file(path, digest, limit)

        with patch("aemeath_decoder._check_file", side_effect=only_patch):
            apply_decoder(self.dec, profile)

    def test_shared_files(self):
        a = select_profile(ROOT / "models", "r32")
        self.assertEqual(self.profile.refiner, a.refiner)
        self.assertEqual(self.profile.sovits, a.sovits)
        self.assertEqual(self.profile.gpt, a.gpt)
        self.assertEqual(self.profile.deliveries, a.deliveries)
        self.assertTrue(self.profile.r3_family)
        self.assertEqual(self.profile.decoder.name, "decoder.safetensors")
        self.apply(a)
        self.assertFalse(hasattr(self.dec, "aemeath_update"))

    def test_apply_once(self):
        self.apply(self.profile)
        self.apply(self.profile)
        for n, v in self.weights.items():
            self.assertTrue(torch.equal(self.params[n], v * self.profile.decoder_scale))
        self.assertTrue(self.params["conv_pre.weight"].eq(1).all())
        with self.assertRaises(RuntimeError):
            self.apply(
                replace(self.profile, decoder_scale=self.profile.decoder_scale / 2)
            )

    def test_bad_shape(self):
        self.params["conv_post.weight"] = torch.zeros(5)
        with self.assertRaises(ValueError):
            self.apply(self.profile)
        self.assertTrue(all(self.params[n].eq(0).all() for n in self.weights))

    def test_bad_hash(self):
        with self.assertRaises(ValueError):
            self.apply(replace(self.profile, decoder_sha256="0" * 64))
        self.assertFalse(hasattr(self.dec, "aemeath_update"))

    def test_bad_scale(self):
        for scale in (-1.0, 0.0, float("nan"), 2.01, None, True):
            with self.assertRaises(ValueError):
                self.apply(replace(self.profile, decoder_scale=scale))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
