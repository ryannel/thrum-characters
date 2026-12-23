"""Geometry and channel checks independent of private portraits and Blender."""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from take_eyes import shell, globe, gaze


class Eyes(unittest.TestCase):
    def test_export_sampling(self):
        for t in np.arange(421) / 60:
            g = gaze(t)
            self.assertTrue(all(0 <= v <= 1 for v in g.values()))
            self.assertEqual(g["lookLeft"] * g["lookRight"], 0.0)
            self.assertEqual(g["lookUp"] * g["lookDown"], 0.0)
        for t in (0.63, 2.65, 4.01, 6.31):
            for frame in (np.floor(60 * t), np.ceil(60 * t)):
                self.assertGreater(gaze(frame / 60)["eyeBlinkLeft"], 0.99)

    def test_closed_surface(self):
        for r in (np.array([14, 12, 11]), np.array([19, 15, 14])):
            v, f = shell(r)
            np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=1.0e-7)
            e = np.sort(np.stack([f, np.roll(f, 1, 1)], -1).reshape(-1, 2), 1)
            _, counts = np.unique(e, axis=0, return_counts=True)
            self.assertTrue((counts == 2).all())
            self.assertEqual(len(v) - len(counts) + len(f), 2)
            a, b, c = v[f].transpose(1, 0, 2)
            self.assertTrue(((np.cross(b - a, c - a) * a).sum(1) > 0).all())

    def test_gaze_keys_preserve_envelope(self):
        r = np.array([17.0, 13.0, 12.0])
        c = np.array([31.0, 1.0, -12.0])
        m = globe(
            1, (c, r, None), [30.8, 0.7], np.ones(3) * 0.06, np.zeros(3), {"Head": None}
        )
        for d in m.shapes.values():
            np.testing.assert_allclose(
                np.linalg.norm(((m.v + d) * 100 - c) / r, axis=1), 1.0, atol=1.0e-7
            )
        self.assertTrue(np.isfinite(m.colors).all())
