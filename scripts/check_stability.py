"""Signal tests for pitch stabilization. Does not need weights, a GPU or any recordings."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.signal import hilbert

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "AemeathVoice_Portable/gpt_sovits"))
from aemeath_stability import apply_stability, correction, PRESETS

TIME = np.arange(32000) / 32000.


def tone(pitch):
    phase = 2 * np.pi * pitch.cumsum() / 32000
    return (.22 * np.sin(phase)).astype(np.float32)


def track(signal):
    # An independent instantaneous-frequency estimate for single-tone tests.
    phase = np.unwrap(np.angle(hilbert(signal.astype(np.float64))))
    f = np.diff(phase) * 32000 / (2 * np.pi)
    hz = f[1600:-1599].reshape(-1, 160).mean(1)
    return 12 * np.log2(hz / 240.)


class StabilityTest(unittest.TestCase):
    def test_disabled(self):
        wave = tone(240 + 10 * np.sin(2 * np.pi * 13 * TIME))
        self.assertIs(apply_stability(wave, "off"), wave)
        with self.assertRaises(ValueError):
            apply_stability(wave, "unsupported")

    def test_invalid(self):
        for x in [np.ones((2, 3200)), np.array([1, np.nan])]:
            with self.assertRaises(ValueError):
                apply_stability(x, "balanced")

    def test_silence_and_short(self):
        for a in [np.zeros(32000), np.zeros(0), np.linspace(0, .1, 3100, dtype=np.float32)]:
            for preset in PRESETS:
                np.testing.assert_array_equal(apply_stability(a, preset), a)

    def test_constant(self):
        x = tone(np.full(len(TIME), 240.))
        for preset in PRESETS:
            np.testing.assert_allclose(apply_stability(x, preset), x, atol=1.e-5)

    def test_fast(self):
        x = tone(240 + 10 * np.sin(2 * np.pi * 13 * TIME))
        base = track(x)
        for preset, cfg in PRESETS.items():
            shift = correction(x, **cfg)
            y = apply_stability(x, preset)
            after = track(y)
            self.assertEqual(len(y), len(x))
            self.assertTrue(np.isfinite(y).all())
            self.assertLessEqual(abs(shift).max(), 32 * cfg.get("span", 1.))
            self.assertLess(abs(np.diff(shift)).max(), .075)
            self.assertLess(after.std(), base.std() * .85)
            self.assertLess(abs(after.mean() - base.mean()), .03)

    def test_glide_and_slow_movement(self):
        for f in [195 + TIME * 116, 240 + 12 * np.sin(2 * np.pi * 2 * TIME)]:
            x = tone(f)
            base = track(x)
            for preset in PRESETS:
                after = track(apply_stability(x, preset))
                self.assertLess(abs(after.std() - base.std()), .09)

    def test_pauses_and_determinism(self):
        x = tone(240 + 10 * np.sin(2 * np.pi * 13 * TIME))
        x[11000:20000] = 0.
        original = x.copy()
        for preset in PRESETS:
            y = apply_stability(x, preset)
            np.testing.assert_array_equal(x, original)
            np.testing.assert_array_equal(y[11100:19900], x[11100:19900])
            np.testing.assert_array_equal(y, apply_stability(x, preset))


if __name__ == "__main__":
    unittest.main()
