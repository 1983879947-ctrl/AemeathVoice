"""Model-free checks for the R3 synthesis safeguards."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "AemeathVoice_Portable" / "gpt_sovits"))
from aemeath_quality import (
    InvalidPrediction,
    checked_prediction,
    join_32k,
    level_32k,
    semantic_problem,
    split_mandarin,
)


class QualityTest(unittest.TestCase):
    def test_semantic_loops(self):
        self.assertIsNone(semantic_problem(list(range(51)) + [486] * 11, 22))
        self.assertIsNotNone(semantic_problem(list(range(51)) + [486] * 547, 22))
        self.assertIsNotNone(semantic_problem([1, 2, 3] * 12, 15))
        self.assertIsNotNone(semantic_problem(list(range(600)), 185))
        self.assertIsNotNone(semantic_problem([], 12))
        self.assertIsNotNone(semantic_problem(list(range(22)), 50))
        self.assertIsNotNone(semantic_problem(list(range(200)), 15))

    def test_short_mandarin_clause(self):
        # 3.68 s for a 31-syllable sentence stopped at its second comma.
        draft = list(range(92))
        self.assertEqual(semantic_problem(draft, 65, mandarin=True), "short Mandarin clause")
        self.assertIsNone(semantic_problem(draft, 65))
        self.assertIsNone(semantic_problem(list(range(56)), 27, mandarin=True))
        result, seed = checked_prediction(
            lambda s, i: draft if i == 0 else list(range(151)), 65, 17, mandarin=True
        )
        self.assertEqual((len(result), seed), (151, 9990))

    def test_regenerate_entire_sentence(self):
        seen = []

        def predict(seed, attempt):
            seen.append(seed)
            if not attempt:
                return [486] * 140
            return list(range(56))

        codes, chosen = checked_prediction(predict, 18, 123)
        self.assertEqual(codes, list(range(56)))
        self.assertEqual(seen, [123, chosen])
        self.assertNotEqual(chosen, 123)
        self.assertEqual((codes, chosen), checked_prediction(predict, 18, 123))

    def test_retry_bound_and_errors(self):
        with self.assertRaises(InvalidPrediction):
            checked_prediction(lambda *_: [1] * 80, 30, 10)
        with self.assertRaisesRegex(RuntimeError, "GPU failure"):
            checked_prediction(lambda *_: self.fail_gpu(), 30, 10)

    @staticmethod
    def fail_gpu():
        raise RuntimeError("GPU failure")

    def test_split(self):
        short = "你好，我是爱弥斯。今天想和你分享一个小秘密。"
        self.assertEqual(split_mandarin(short), [short])
        paragraph = short * 3 + "请记住123456789这个数字。" + "星星" * 50
        chunks = split_mandarin(paragraph)
        self.assertEqual("".join(chunks), paragraph)
        self.assertLessEqual(max(map(len, chunks)), 38)
        self.assertTrue(any("123456789" in part for part in chunks))
        self.assertEqual(split_mandarin("一" * 39), ["一" * 36, "一" * 3])
        for text in ("", "  ", "？！……"):
            with self.assertRaises(ValueError):
                split_mandarin(text)

    def test_loudness(self):
        x = np.sin(2 * np.pi * 1000 * np.arange(32000) / 32000).astype("float32") * .1
        y = level_32k(x)
        self.assertEqual(y.shape, x.shape)
        self.assertEqual(y.dtype, np.float32)
        np.testing.assert_allclose(y, x * (y[5] / x[5]), atol=1e-6)
        self.assertTrue(.12 < y.max() < .16)
        x[0] = 1.
        self.assertLessEqual(np.abs(level_32k(x)).max(), .89001)
        for v in (np.zeros(16000), [], [1., float("nan")]):
            with self.assertRaises(ValueError):
                level_32k(v)

    def test_join(self):
        x = np.ones(6000, dtype=np.float32) * .2
        self.assertIs(join_32k([("问好", x)]), x)
        z = join_32k([("问好。", x), ("再见。", x)])
        self.assertTrue(np.all(z[5999:-5999] == 0))
        self.assertEqual(len(z), len(x) * 2 + 5120)
        self.assertEqual(z[0], x[0])
        self.assertEqual(z[-1], x[-1])


if __name__ == "__main__":
    unittest.main()
