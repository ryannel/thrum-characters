"""One-pass prompt generation and immutable replay, with no network calls."""

import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import sys
import json
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proof/100-cast"))
import cache100
import original
from edit import h3


class Archive(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        mock = patch.object(cache100, "RUNS", Path(tmp.name) / "runs")
        mock.start()
        self.addCleanup(mock.stop)

    def test_one_pass(self):
        k = original.frame("front", full=True)
        a = cache100.read(cache100.pin(k))
        self.assertEqual(list(a.values()).count(a["sampler"]), 1)
        self.assertEqual(a["sampler"]["inputs"]["steps"], 12)
        self.assertEqual(a["sampler"]["inputs"]["model"], ["base", 0])
        self.assertEqual(a["latent"]["inputs"]["width"], 1536)
        self.assertEqual(cache100.read(cache100.folder(k) / "plan.json")["inputs"], {})
        self.assertNotIn("LoadImage", str(a))
        self.assertIn("opaque cobalt", a["positive"]["inputs"]["text"])
        self.assertEqual(k, original.frame("front", full=True))
        with self.assertRaises(FileExistsError):
            original.frame("front", full=False)

    def test_replay(self):
        k = original.frame("turn", "head", "turn")
        p = cache100.folder(k)
        g = cache100.read(cache100.pin(k))
        Image.new("RGB", (1024, 1280)).save(cache100.photo(k))
        hist = cache100.write(
            p / "history.json", dict(prompt=[0, "abc", g], status={"completed": True})
        )
        record = cache100.write(
            p / "receipt.json",
            dict(
                size=[1024, 1280],
                graph=cache100.digest(cache100.pin(k)),
                history=cache100.digest(hist),
                sha=cache100.digest(cache100.photo(k)),
            ),
        )
        self.assertEqual(cache100.verify(k), json.loads(record.read_text()))
        cache100.photo(k).write_bytes(b"corrupted")
        with self.assertRaises(ValueError):
            cache100.verify(k)

    def test_scoped(self):
        for k in ["..", "/a", "my-folder", "file.png", " a", "a b", "a/b"]:
            with self.assertRaises(ValueError):
                cache100.folder(k)

    def test_conditions(self):
        with self.assertRaises(ValueError):
            h3("<Picture 1> only", ["a", "b"], (768, 1024))
        g = h3("<Picture 1> and <Picture 2>", ["a", "b"], (768, 1024))
        self.assertEqual(g["condition"]["inputs"]["images.image_2"], ["src2", 0])
        self.assertEqual(g["src2"]["inputs"]["image"], "b.png")
        self.assertEqual(g["schedule"]["inputs"]["steps"], 6)
