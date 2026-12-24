"""An isolated subject may not share a source index or output with the original."""

from pathlib import Path
import tempfile
import sys
import unittest
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proof/98-sculpt"))
from subject98 import select


class SculptSubject(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.home = self.root / ".cache/sculpt98/new"
        self.home.mkdir(parents=True)

    def load(self, **change):
        props = dict(
            id="new", folder="test/capture", stem="Study", years=52, frame="male"
        )
        (self.home / "subject.json").write_text(json.dumps(props | change))
        return select("new", self.root)

    def test_isolation(self):
        s = self.load()
        old = select("", self.root)
        self.assertEqual(old, select("E", self.root))
        self.assertEqual(old.glb, "Orla-E.glb")
        self.assertEqual(old.years, 26)
        self.assertEqual(old.raw, self.root / ".cache/body83/turn")
        self.assertEqual(s.home, self.home)
        self.assertEqual(s.blend, "Study.blend")
        self.assertEqual(s.glb, "Study.glb")
        self.assertEqual(s.years, 52)
        self.assertNotEqual(s.raw, old.raw)
        self.assertNotEqual(s.home, old.home)

    def test_invalid(self):
        for key in ["../E", "../new", "a/b", "New", "\nnew", " ", "."]:
            with self.assertRaises(ValueError):
                select(key, self.root)
        for kwargs in [
            dict(folder="."),
            dict(folder="../sources"),
            dict(folder="/"),
            dict(id="E"),
            dict(years=True),
            dict(years=16),
            dict(stem="a/b"),
            dict(frame="unknown"),
        ]:
            with self.assertRaises(ValueError):
                self.load(**kwargs)

    def test_symlink(self):
        (self.root / ".cache/sculpt98/sibling").symlink_to(
            self.home, target_is_directory=True
        )
        with self.assertRaises(ValueError):
            select("sibling", self.root)
