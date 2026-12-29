"""Test source and portable model selection without installing torch or downloading weights."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "AemeathVoice_Portable" / "gpt_sovits"))
from aemeath_profiles import select_profile


class VoiceTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.models = Path(tmp.name)
        self.info = {
            "model": "r3-demo",
            "gpt": "demo.ckpt",
            "sovits": "demo.pth",
            "reference": "demo.wav",
            "version": "v2Pro",
            "sampling": {"top_k": 20, "top_p": .74, "temperature": .74},
        }

    def write(self, folder, data=None):
        root = self.models / folder
        root.mkdir(exist_ok=True)
        (root / "manifest.json").write_text(json.dumps(data or {}), encoding="utf-8")

    def test_defaults(self):
        self.assertEqual(select_profile(self.models).variant, "original")
        self.write("local_r2")
        self.assertEqual(select_profile(self.models).gpt.parent.name, "local_r2")
        self.write("r2")
        self.assertEqual(select_profile(self.models).gpt.parent.name, "r2")
        self.write("r3", self.info)
        voice = select_profile(self.models)
        self.assertEqual(voice.name, "r3-demo")
        self.assertEqual(voice.sampling, self.info["sampling"])
        self.assertEqual(voice.sovits, self.models / "r3" / "demo.pth")
        self.assertEqual(voice.reference, self.models / "reference" / "demo.wav")

    def test_explicit_selection(self):
        for variant in ("r2", "r3"):
            with self.assertRaises(FileNotFoundError):
                select_profile(self.models, variant)
        self.write("r2")
        self.write("r3", self.info)
        for variant in ("r2", "r3", "original"):
            self.assertEqual(select_profile(self.models, variant).variant, variant)
        self.assertEqual(select_profile(self.models, "r2").reference.name, "story_153.wav")
        self.assertEqual(select_profile(self.models, "original").reference.name, "basic_121029.wav")
        with self.assertRaises(ValueError):
            select_profile(self.models, "invalid")

    def test_paths_must_be_plain_names(self):
        for invalid in ("../model.ckpt", "C:\\input", ".", "", "a/b"):
            self.write("r3", {**self.info, "gpt": invalid})
            with self.assertRaises(ValueError):
                select_profile(self.models)
            self.assertEqual(select_profile(self.models, "original").variant, "original")


if __name__ == "__main__":
    unittest.main()
