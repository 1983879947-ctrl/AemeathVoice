"""Test source and portable model selection without installing torch or downloading weights."""
import hashlib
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
        for variant in ("r2", "r3", "r31"):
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

    def test_acoustic_upgrade_shares_gpt(self):
        self.write("r3", self.info)
        self.write("r31", dict(self.info, model="r31-demo", gpt_source="r3",
                               sovits="upgrade.pth", stability="strong"))
        new = select_profile(self.models, "r31")
        old = select_profile(self.models, "r3")
        self.assertEqual(new.gpt, old.gpt)
        self.assertEqual(new.sovits, self.models / "r31" / "upgrade.pth")
        self.assertEqual(new.stability, "strong")
        self.assertEqual(old.stability, "off")
        self.assertTrue(new.r3_family and old.r3_family)
        self.assertFalse(select_profile(self.models, "original").r3_family)
        self.assertEqual(select_profile(self.models).variant, "r31")

    def test_pointer_fallback_with_installed_r3(self):
        self.write("r3", self.info)
        self.write("r31", dict(self.info, model="r31-demo", gpt_source="r3"))
        old = select_profile(self.models, "r3")
        new = select_profile(self.models, "r31")
        old.reference.parent.mkdir()
        for p in (old.gpt, old.sovits, old.reference):
            p.write_bytes(bytes(2048))
        new.sovits.write_bytes(b"version https://git-lfs.github.com/spec/v1")
        self.assertEqual(select_profile(self.models).name, old.name)
        self.assertEqual(select_profile(self.models, "r31").name, new.name)
        new.sovits.write_bytes(bytes(2048))
        self.assertEqual(select_profile(self.models).name, new.name)

    def test_reject_invalid_upgrade(self):
        for fields in ({"gpt_source": "../r3"}, {"stability": "maximum"},
                       {"sovits": "D:demo.pth"}, {"reference": None}):
            self.write("r31", dict(self.info, **fields))
            with self.assertRaises(ValueError):
                select_profile(self.models, "r31")

    def test_delivery_selection(self):
        item = dict(label="轻快", text="测试台词。", codes=list(range(80)))
        data = dict(version=1, entries={"bright": item})
        source = json.dumps(data)
        details = dict(self.info, prosody_sha256=hashlib.sha256(source.encode()).hexdigest())
        self.write("r31", details)
        path = self.models / "r31" / "prosody.json"
        path.write_text(source, encoding="utf-8")
        profile = select_profile(self.models, "r31")
        self.assertEqual(profile.delivery("bright", "zh"), item)
        self.assertIsNone(profile.delivery("default", "zh", True))
        self.assertIsNone(profile.delivery("default", "ja"))
        for args in (("bright", "zh", True), ("bright", "ja"), ("new", "zh")):
            with self.assertRaises(ValueError):
                profile.delivery(*args)
        path.write_text(source + " ", encoding="utf-8")
        with self.assertRaises(ValueError):
            select_profile(self.models)
        for invalid in ([4], [True] * 80, [1024] * 80, [-1] * 80):
            item["codes"] = invalid
            source = json.dumps(data)
            self.write("r31", dict(self.info, prosody_sha256=hashlib.sha256(source.encode()).hexdigest()))
            path.write_text(source, encoding="utf-8")
            with self.assertRaises(ValueError):
                select_profile(self.models)

    def test_paths_must_be_plain_names(self):
        for invalid in ("../model.ckpt", "C:\\input", ".", "", "a/b"):
            self.write("r3", {**self.info, "gpt": invalid})
            with self.assertRaises(ValueError):
                select_profile(self.models)
            self.assertEqual(select_profile(self.models, "original").variant, "original")


    def test_adaptive(self):
        digest = hashlib.sha256(b"test").hexdigest()
        info = dict(self.info, gpt_source="r3", sovits_source="r31", prosody_source="r31",
                    refiner="refiner.safetensors", sha256={"refiner.safetensors":digest},
                    correction={"version":1}, stability="strong")
        self.write("r32", info)
        profile = select_profile(self.models, "r32")
        self.assertTrue(profile.r3_family)
        self.assertEqual(profile.gpt.parent.name, "r3")
        self.assertEqual(profile.sovits.parent.name, "r31")
        self.assertEqual(profile.refiner.parent.name, "r32")
        self.assertEqual(profile.refiner_sha256, digest)
        for invalid in ({"refiner":"../weights.safetensors"}, {"sovits_source":"../r3"},
                        {"prosody_source":"test"}, {"sha256":{}}, {"correction":None}):
            self.write("r32", {**info, **invalid})
            with self.assertRaises(ValueError):
                select_profile(self.models,"r32")


if __name__ == "__main__":
    unittest.main()
