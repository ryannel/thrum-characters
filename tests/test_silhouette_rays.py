"""Known cameras, a shared sphere, translated evidence and clipping."""

from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.stage import Lens
from inspection.silhouette_rays import Frontier, contour, clearance


class Outline(unittest.TestCase):
    def setUp(self):
        self.c = {}
        self.fg = {}
        self.loops = {}
        size = np.array([402.0, 434.0])
        pp = (size - 1) / 2.0
        self.focus = 1500.0
        for key, yaw, distance in [
            ("A", 0, 500.0),
            ("B", 55.0, 570.0),
            ("C", -52.0, 460.0),
        ]:
            rot = Rotation.from_euler("Y", yaw, degrees=True).as_matrix()
            self.c[key] = Lens(
                size, rot, np.zeros(3), self.focus / distance, pp, 1.0 / distance
            )
            r = self.focus * 40.0 / np.sqrt(distance**2 - 40.0**2)
            v = np.arange(4096) * np.pi / 2048.0
            self.loops[key] = pp[None, :] + r * np.column_stack([np.cos(v), np.sin(v)])
            y, x = np.indices((434, 402))
            self.fg[key] = (x - pp[0]) ** 2 + (y - pp[1]) ** 2 < r * r

    def support(self):
        return Frontier(
            {k: c.size for k, c in self.c.items()},
            self.loops,
            self.focus,
            pivot=np.zeros(3),
        )

    def test_exact_plane_and_shift(self):
        s = self.support().evaluate(self.c)
        self.assertTrue(s["valid"].all())
        self.assertTrue(np.all(s["vertical"] > 0.99))
        self.assertLess(np.abs(s["error"]).max(), 1.0e-4)
        self.loops["A"][:, 1] += 12.0
        s = self.support().evaluate(self.c)
        self.assertAlmostEqual(s["error"][0], -4.0, delta=0.01)  # Tangency is off axis.
        self.assertAlmostEqual(s["error"][2], 0.0, places=4)

    def test_rays(self):
        def run():
            edges = {k: contour(v, self.c[k].size, 245.0) for k, v in self.fg.items()}
            return clearance(
                self.c, self.fg, edges, np.zeros(3), span=(-64, 64), spacing=0.4
            )

        d = run()
        for v in d.values():
            self.assertGreater(v[:, 0].min(), -0.65)
        self.fg["B"] = np.roll(self.fg["B"], 17, axis=0)
        e = run()
        self.assertLess(e["A"][:, 0].min(), -5.0)

    def test_guards(self):
        self.fg["B"][:210, 176:216] = True
        with self.assertRaises(ValueError):
            contour(self.fg["B"], self.c["B"].size, 230)
        self.c["C"] = self.c["A"]
        with self.assertRaises(ValueError):
            self.support().evaluate(self.c)
