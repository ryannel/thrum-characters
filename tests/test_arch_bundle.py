"""An exact camera graph, a fixed analytic arch, missing views and an outlier."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.camera_test import CameraTest
from inspection.arch_bundle import HeadBundle, archfit, curve, projected, side_index


class Shared(unittest.TestCase):
    def setUp(self):
        angles = dict(
            front=(0, 0, 0),
            low=(0, -28, 0),
            oblique=(42, -2, 0),
            left=(-80, -3, 0),
            right=(80, -3, 0),
        )
        pp = np.array([499.5, 549.5])
        self.scene = CameraTest(
            {k: (1000, 1100) for k in angles},
            angles,
            {k: pp for k in angles},
            4.0,
            2500.0,
        )
        self.cams = self.scene.lenses(self.scene.base)
        self.rim = {}
        self.gaze = {}
        self.face = {}
        self.obs = {}
        self.depth = {}
        self.norm = {}
        rng = np.random.default_rng(42)
        skin = rng.uniform([-40, -14, -8], [40, 31, 20], size=(14, 3))
        eyes = np.array([[-31.0, 4.0, 0.0], [31.0, 4.0, 0.0]])
        names = ["R3", "R2", "R1", "M", "L1", "L2", "L3"]
        subjects = curve(
            np.array([-19.0, -14.0, -9.0, 0.0, 9.0, 14.0, 19.0]),
            np.array([-52.0, 1.0, 0.1, 1.0, 3.0, -11.0]),
        )
        xyz = np.vstack([skin, eyes, subjects])
        xyz[:, 2] -= xyz[:, 2].mean()
        theta = np.arange(1024) * np.pi / 512.0
        for k, c in self.cams.items():
            r = 2500.0 * 90.0 / np.sqrt(625.0**2 - 90.0**2)
            self.rim[k] = pp + r * np.column_stack([np.cos(theta), np.sin(theta)])
            a = c.project(xyz)
            self.gaze[k] = {"eyeR": a[14, :2], "eyeL": a[15, :2]}
            self.face[k] = {str(i): p[:2] for i, p in enumerate(a[:14])}
            self.depth[k] = {str(i): p[2] + 2.0 for i, p in enumerate(a[:14])}
            self.norm[k] = {str(i): c.R[:, 2] for i in range(14)}
            self.obs[k] = {
                n: p[:2]
                for n, p in zip(names, a[-7:])
                if (k != "left" or side_index(n) > 0)
                and (k != "right" or side_index(n) < 0)
            }
        self.solver = HeadBundle(
            self.scene,
            self.face,
            self.gaze,
            self.rim,
            ranges=self.depth,
            normals=self.norm,
            pivot=(0.0, 0.0, 0.0),
        )

    def test_exact(self):
        c, p, result = self.solver.fit(self.obs)
        self.assertTrue(result["ordered"] and result["concave"])
        self.assertLess(result["teeth"]["total"]["rms"], 0.002)
        self.assertLess(result["face"]["total"]["rms"], 0.002)
        self.assertLess(result["eyes"]["total"]["rms"], 0.002)
        ideal = archfit(c, self.obs)
        self.assertLess(projected(c, ideal, self.obs)["total"]["rms"], 0.002)
        self.assertEqual(len(result["sides"]), 10)

    def test_holdout(self):
        without = {k: z for k, z in self.obs.items() if k != "left"}
        c, p, s = self.solver.fit(without)
        pred = projected(c, p, {"left": self.obs["left"]})
        self.assertLess(pred["total"]["rms"], 0.05)
        # Compare on the same held images after moving only one landmark.
        self.obs["left"]["L1"] += np.array([-18.0, 24.0])
        altered = projected(c, p, {"left": self.obs["left"]})
        self.assertAlmostEqual(altered["total"]["max"], 30.0, delta=0.05)
        self.assertLess(altered["total"]["median"], 0.05)
        self.assertNotIn("left", s["teeth"]["errors"])

    def test_update_only_held_camera(self):
        import copy

        without = {k: z for k, z in self.obs.items() if k != "right"}
        c, p, s = self.solver.fit(without)
        orig = copy.deepcopy(s)
        new, rec = self.solver.one_lens(s, "right", self.obs["right"])
        self.assertEqual(orig, s)
        for k in without:
            self.assertTrue(np.allclose(c[k].R, new[k].R))
            self.assertTrue(np.allclose(c[k].origin, new[k].origin))
        self.assertLess(rec["added"]["total"]["rms"], 0.05)
        with self.assertRaises(ValueError):
            self.solver.one_lens(s, "left", self.obs["left"])

    def test_missing(self):
        c, p, s = self.solver.fit(None)
        self.assertEqual(s["teeth"]["total"], {"n": 0})
        r = projected(c, p, self.obs)
        self.assertGreater(r["observations"], 0)
        self.assertNotIn("rms", r["total"])
        with self.assertRaises(ValueError):
            self.solver.fit(self.obs, weight=-1)
        with self.assertRaises(ValueError):
            self.solver.fit({"ghost": {}})
        with self.assertRaises(ValueError):
            self.solver.fit({"front": {"M": np.array([240.0, 300.0])}})
        with self.assertRaises(ValueError):
            side_index("fake")
