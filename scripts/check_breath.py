import tempfile
import unittest
from pathlib import Path
import numpy as np
import soundfile as sf
from analyze_breath import detect, measure


def utterance(gap=0.25, noise=True):
    t = np.arange(32000) / 32000
    x = np.zeros_like(t)
    if noise:
        rng = np.random.default_rng(2026)
        x[3200:8320] = (
            rng.normal(size=5120) * 0.014 * np.sin(np.pi * np.arange(5120) / 5120)
        )
    start = 8320 + round(gap * 32000)
    x[start:] = 0.11 * np.sin(2 * np.pi * 273 * t[start:])
    return x.astype(np.float32)


class TestOnset(unittest.TestCase):
    def test_isolation(self):
        v = detect(utterance())
        self.assertEqual(v["lead"], 1)
        self.assertEqual(v["inside"], 0)
        self.assertGreater(v["events"][0]["gap"], 0.16)
        self.assertAlmostEqual(v["first"], 0.51, delta=0.025)

    def test_no_speech(self):
        for n in (1200, 64000):
            v = detect(np.zeros(n, dtype=np.float32))
            self.assertIsNone(v["first"])
            self.assertEqual(v["lead"], 0)

    def test_no_separate_event(self):
        for x in (utterance(noise=False), utterance(gap=0.012)):
            self.assertEqual(detect(x)["lead"], 0)

    def test_periodic(self):
        x = utterance(noise=False)
        x[3200:8320] = 0.018 * np.sin(2 * np.pi * 320 * np.arange(5120) / 32000)
        self.assertEqual(detect(x)["lead"], 0)

    def test_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "test.wav"
            sf.write(wav, utterance(), 32000)
            original = wav.read_bytes()
            self.assertEqual(measure(wav)["lead"], 1)
            self.assertEqual(wav.read_bytes(), original)
            sf.write(wav, utterance(), 24000)
            with self.assertRaises(ValueError):
                measure(wav)


if __name__ == "__main__":
    unittest.main()
