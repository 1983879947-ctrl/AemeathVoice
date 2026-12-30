"""Resource, prompt and CLI checks. No GPU or downloads."""

import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from dual import resources
import aemeath_dual


class ResourceTests(unittest.TestCase):
    def test_index(self):
        raw = resources.dependencies()
        self.assertTrue({"cv3/hift.pt", "cv3/flow.pt", "cv3/llm.pt"} <= set(raw))
        for item in raw.values():
            self.assertRegex(item["sha256"], r"^[0-9a-f]{64}$")
            self.assertGreaterEqual(item["bytes"], 0)
            self.assertRegex(item["url"], r"/[0-9a-f]{40}/")
        self.assertTrue(all(s.startswith(("cv3/", "code/")) for s in raw))

    def test_check_requires_no_remote(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(resources, "urlopen", side_effect=AssertionError),
        ):
            with self.assertRaises(FileNotFoundError):
                resources.prepare(Path(folder))
            self.assertFalse(list(Path(folder).iterdir()))

    def test_asset_paths(self):
        with TemporaryDirectory() as folder:
            entry = Path(folder) / "index.json"
            for name in (
                "code/../a",
                "cv3/../f.pt",
                "cv3/C:/escape",
                "code/abc\\lk",
                "other/random",
            ):
                entry.write_text(
                    json.dumps({name: {"url": "https://huggingface.co/path"}}), "utf-8"
                )
                with (
                    patch.object(resources, "INDEX", entry),
                    self.assertRaises(ValueError),
                ):
                    resources.dependencies()

    def test_corruption(self):
        with TemporaryDirectory() as folder:
            file = Path(folder) / "asset"
            file.write_bytes(b"real")
            entry = {"bytes": 4, "sha256": resources.checksum(file)}
            self.assertTrue(resources.valid(file, entry))
            file.write_bytes(b"fake")
            self.assertFalse(resources.valid(file, entry))

    def test_cache_resume(self):
        class Body(io.BytesIO):
            status = 206
            headers = {"Content-Range": "bytes 2-3/4"}

        with TemporaryDirectory() as folder:
            file = Path(folder) / "local"
            original = Path(folder) / "source"
            original.write_bytes(b"abcd")
            record = {
                "bytes": 4,
                "sha256": resources.checksum(original),
                "url": "https://huggingface.co/example",
            }
            file.with_suffix(".partial").write_bytes(b"ab")
            with patch.object(resources, "urlopen", return_value=Body(b"cd")) as fetch:
                resources._get(file, record)
                self.assertEqual(fetch.call_args.args[0].headers["Range"], "bytes=2-")
            self.assertEqual(file.read_bytes(), original.read_bytes())

    def test_cli_validation(self):
        with patch.object(sys, "argv", ["dual", "--text", "早上好。", "--seed", "17"]):
            args = aemeath_dual.parameters()
            self.assertEqual(args.seed, 17)
            self.assertEqual(args.stability, "strong")
            self.assertEqual(args.reading, "153")
            self.assertEqual(args.vocoder, "original")
            self.assertFalse(args.r32)
        for wrong in (
            ["--text", " "],
            ["--text", "测试", "--reading", "bad"],
            ["--text", "测试", "--vocoder", "bad"],
            ["--text", "测试", "--seed", "-2"],
            ["--text", "测试", "--output", "not-an-audio.json"],
            ["--interactive", "--output", "a.wav"],
        ):
            with (
                patch.object(sys, "argv", ["dual", *wrong]),
                patch.object(sys, "stderr", io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                aemeath_dual.parameters()

    def test_short_reading_and_vocoder(self):
        with patch.object(
            sys,
            "argv",
            [
                "dual",
                "--text",
                "听我说。",
                "--reading",
                "short",
                "--r32",
                "--vocoder",
                "bigvgan",
            ],
        ):
            args = aemeath_dual.parameters()
            self.assertEqual(args.reading, "short")
            self.assertTrue(args.r32)
            self.assertEqual(args.vocoder, "bigvgan")

    def test_reference(self):
        root = aemeath_dual.ROOT / "models/dual"
        spec = json.loads((root / "spec.json").read_text("utf8"))
        self.assertEqual(
            spec["reading153"]["features"],
            resources.checksum(root / "story153.safetensors"),
        )
        self.assertEqual(
            spec["features"], resources.checksum(root / "story301.safetensors")
        )


if __name__ == "__main__":
    unittest.main()
