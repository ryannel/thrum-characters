"""The index set is fixed before the observation scaffold deforms."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from clay import registration as reg, rig


class TestScaffoldCrop(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        # One quad outside every measured ray can enter the subdivision
        # support during fitting without moving a single compared point.
        q = np.arange(8).reshape((2, 4))
        tags = np.array([2, 0])
        box = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
        self.raw = np.vstack([box - [0, 190, 0], box])
        self.fitted = self.raw.copy()
        self.fitted[:4, 1] += 5
        points = np.zeros((478, 2))
        recipe = {"pupilSpanMm": 62.5}
        for target, attr, result in (
            (rig, "islands", (q, None, tags)),
            (reg, "inputs", ({}, points, {"recipe": recipe})),
            (reg, "template", self.raw),
        ):
            context = patch.object(target, attr, return_value=result)
            context.start()
            self.addCleanup(context.stop)
        source = self.root / "source.json"
        source.write_text(json.dumps({"recipe": recipe}))
        scaffold = self.root / "scaffold.npz"
        np.savez(scaffold, body=self.fitted, p=points, points=points)
        tri, expected = self.cut(self.raw)
        latest, actual = self.cut(self.fitted)
        np.testing.assert_array_equal(expected, actual)
        self.assertNotEqual(reg.digest(tri), reg.digest(latest))
        self.report = dict(
            span=62.5, neckCut=reg.NECK_CUT, pack=reg.sha(source),
            reference=reg.sha(scaffold), comparisonTriangles=reg.digest(tri),
        )

    def cut(self, initial):
        support = reg.Surface(initial)
        x = support.smooth(self.fitted)
        t = reg.head_triangles(x, support.tri, 62.5)
        return t, x[t]

    def read(self):
        (self.root / "cameras.json").write_text(json.dumps(self.report))
        return reg.load(self.root, self.root)

    def test_reload_uses_original_subdivision_and_fitted_positions(self):
        body, *_, report = self.read()
        np.testing.assert_array_equal(body, self.fitted)
        self.assertEqual(report, self.report)

    def test_changed_cut_or_triangle_indices_still_rejected(self):
        for key, invalid in (("neckCut", -2.0), ("comparisonTriangles", "bad")):
            with self.subTest(key=key), patch.dict(self.report, {key: invalid}):
                with self.assertRaisesRegex(ValueError, "Different observation cut"):
                    self.read()

    def test_modified_scaffold_still_rejected(self):
        with (self.root / "scaffold.npz").open("ab") as file:
            file.write(b"changed")
        with self.assertRaisesRegex(ValueError, "Different observation or camera"):
            self.read()

