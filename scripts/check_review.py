"""Tests for local draft selection, independent of the optional ONNX downloads."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "AemeathVoice_Portable" / "gpt_sovits"))
from aemeath_quality import InvalidPrediction
from aemeath_readback import distance, syllables
from aemeath_review import available, choose, periodicity, rank, reviewer


def render(i):
    return np.array([i], dtype=np.float32), i + 30


def measure(_, wav):
    return {"quality": -abs(1 - float(wav[0])), "edits": int(wav[0] != 1)}


class ReviewTest(unittest.TestCase):
    def test_text(self):
        self.assertEqual(syllables("你好，世界！"), syllables("你 好 世界"))
        self.assertEqual(syllables("三点15分"), syllables("三点十五分"))
        self.assertEqual(distance(syllables("不许反悔哦"), syllables("不许反悔")), (1, 1, 0))
        self.assertEqual(distance(["x"], ["y"]), (1, 0, 0))
        self.assertEqual(distance([], ["x"]), (1, 0, 1))

    def test_choose(self):
        audit = []
        wav = choose("你好", render, 3, measure, audit)
        np.testing.assert_array_equal(wav, [1.])
        self.assertEqual(audit, [{"draft": 2, "edits": 0, "seed": 31}])
        self.assertEqual(choose("你好", render, 3, lambda t, w: {"quality": 0, "edits": 0})[0], 0.)

    def test_retries(self):
        def bad(i):
            raise InvalidPrediction("bad prediction")

        def sometimes(i):
            return bad(i) if i == 1 else render(i)

        self.assertEqual(choose("你好", sometimes, 2, measure)[0], 0.)
        with self.assertRaises(InvalidPrediction):
            choose("你好", bad, 3, measure)
        with self.assertRaises(ValueError):
            choose("你好", render, 5, measure)
        with self.assertRaises(ZeroDivisionError):
            choose("你好", lambda i: 1 / 0, 2, measure)

    def test_no_installer_on_request(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"AEMEATH_REVIEW_DIR": folder}):
            reviewer.cache_clear()
            self.assertFalse(available())
            with self.assertRaises(ValueError):
                reviewer()
            self.assertFalse(list(Path(folder).iterdir()))

    def test_pitch(self):
        x = np.sin(2 * np.pi * 242 * np.arange(16000) / 16000)
        residual, _, pitch, strength, span, voiced = periodicity(x)
        self.assertLess(abs(pitch - 242), 1.)
        self.assertGreater(strength, .95)
        self.assertGreater(voiced, .9)
        self.assertLess(residual + span, .1)
        self.assertTrue(np.isfinite(periodicity(np.zeros(32000))).all())

    def test_rank(self):
        r = dict(edits=0, delete=0, insert=0, conf=-.08, conf10=-.18, story_fit=.8, studio_fit=.75,
                 shake=.65, cycle=.48, clarity=.94, pitch=260, span=10, len=12, dur=3.)
        for change in (dict(edits=1, delete=1), dict(shake=1.5), dict(story_fit=.65), dict(span=.4)):
            self.assertGreater(rank(r), rank({**r, **change}))


if __name__ == "__main__":
    unittest.main()
