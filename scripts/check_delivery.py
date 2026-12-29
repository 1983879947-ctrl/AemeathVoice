"""Request-local preset retries. Requires the inference dependencies, no weights or GPU."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "AemeathVoice_Portable" / "gpt_sovits"))
import aemeath_r3 as voice
from aemeath_quality import InvalidPrediction


class DeliveryTest(unittest.TestCase):
    def request(self, preset=None, seed=41):
        return voice.synthesize(None, "voice.wav", "提示。", "zh", "出发吧。快点！", "zh",
                                seed=seed, drafts=2, audit=self.reviews, stability="strong",
                                delivery=preset, delivery_status=self.status)

    def setUp(self):
        self.reviews = []
        self.status = {}
        self.preset = {"text": "一起走。", "codes": [41] * 90}

    def test_success(self):
        with patch.object(voice, "_synthesize", return_value=["complete"]) as render:
            self.assertEqual(self.request(self.preset), ["complete"])
        self.assertIs(render.call_args.args[-1], self.preset)
        self.assertFalse(self.status["fallback"])
        self.assertEqual(render.call_count, 1)

    def test_rollback(self):
        calls = []

        def say(*args):
            calls.append(args)
            audit, mode, preset = args[-3:]
            self.assertEqual(mode, "strong")
            self.assertEqual(audit, [])
            audit.append({"draft": 1 if preset else 2})
            if preset:
                raise InvalidPrediction("second clause truncated")
            return ["default"]

        with patch.object(voice, "_synthesize", side_effect=say), \
                patch.object(voice.secrets, "randbelow", return_value=871) as rnd:
            self.assertEqual(self.request(self.preset, -1), ["default"])
        rnd.assert_called_once()
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][:-3], calls[1][:-3])
        self.assertEqual(calls[1][9], 871)
        self.assertIsNone(calls[1][-1])
        self.assertEqual(self.reviews, [{"draft": 2}])
        self.assertTrue(self.status["fallback"])

    def test_default_never_loops(self):
        with patch.object(voice, "_synthesize", side_effect=InvalidPrediction("invalid")) as render:
            with self.assertRaises(InvalidPrediction):
                self.request()
            self.assertEqual(render.call_count, 1)
            with self.assertRaises(InvalidPrediction):
                self.request(self.preset)
            self.assertEqual(render.call_count, 3)
        self.assertEqual(self.reviews, [])

    def test_configuration_error(self):
        with patch.object(voice, "_synthesize", side_effect=ValueError("bad reference")) as render:
            with self.assertRaisesRegex(ValueError, "bad reference"):
                self.request(self.preset)
        self.assertEqual(render.call_count, 1)


if __name__ == "__main__":
    unittest.main()
