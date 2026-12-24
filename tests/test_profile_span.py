"""Known pinholes and projected separations, independent of tooth IDs."""

import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.stage import Lens
from inspection import rig_projection as rp, profile_span as ps


class Profile(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((490, 350))
        line = np.full(len(y), 190.0)
        line[89:120] = 241.0
        line[272:303] = 218.0
        self.face = x < line[:, None]
        self.upper = (y >= 302) & (y < 358) & (x > 86) & (x < 190)

    def test_reflection_and_translation(self):
        def read(face, enamel, side):
            return ps.check(face, dict(likely=enamel), side, 0.16)

        a = read(self.face, self.upper, 1)
        b = read(self.face[:, ::-1], self.upper[:, ::-1], -1)
        c = read(
            np.roll(self.face, (9, 25), (0, 1)), np.roll(self.upper, (9, 25), (0, 1)), 1
        )
        self.assertAlmostEqual(a["main"]["overhang"], 4.8, delta=0.18)
        for t in (b, c):
            for k in ("overhang", "nose_to_teeth", "nose_to_lip", "lower_offset"):
                self.assertAlmostEqual(a["main"][k], t["main"][k])
            self.assertAlmostEqual(ps.separation(a, t)["excess"], 0.0, places=7)

    def test_differential_changes(self):
        def measure(enamel):
            return ps.check(self.face, dict(likely=enamel), 1, 0.16)

        ref = measure(self.upper)
        rt = measure(np.roll(self.upper, -15, axis=1))
        self.assertAlmostEqual(ps.separation(ref, rt)["excess"], 2.4)
        self.assertGreater(ps.separation(ref, rt)["minimum"], 1.0)
        self.assertEqual(ref["main"]["nose_to_lip"], rt["main"]["nose_to_lip"])
        self.assertIsNone(ps.separation(ref, measure(self.upper & False)))
        missing = ps.check(
            self.face, dict(likely=self.upper, core=self.upper & False), 1, 0.16
        )
        self.assertIsNotNone(missing["main"])
        self.assertIsNone(ps.separation(ref, missing))
        with self.assertRaises(ValueError):
            ps.check(self.face, dict(likely=self.upper[1:]), 1, 0.16)
        with self.assertRaises(ValueError):
            ps.boundary(self.face, 0)


class Transfer(unittest.TestCase):
    def setUp(self):
        self.size = np.array([288, 340])
        self.c = {}
        for i, degrees in [("front", 1.0), ("oblique", -54.0)]:
            rot = Rotation.from_euler("y", degrees, degrees=True).as_matrix()
            self.c[i] = Lens(
                self.size,
                rot,
                np.array([2.0, -5.0, 1.0]),
                3.0,
                (self.size - 1.0) * 0.5,
                1.0 / 604.0,
            )
        self.a = np.array([25.0, 19.0, 2.0])
        self.b = np.array([-11.0, 23.0, -2.0])
        self.p = np.random.default_rng(42).normal(size=(50, 3)) * 10.0
        self.rot = Rotation.from_euler(
            "ZYX", [51.0, 13.0, 9.0], degrees=True
        ).as_matrix()

    def test_camera_only(self):
        # A scale change must affect both the focal in px/mm and the
        # reciprocal distance. Physical focal in pixels stays constant.
        post = rp.transfer(self.c, self.a, self.b, self.rot, 1.27)
        for name, c in post.items():
            q = c.project(self.p)
            goal = self.c[name].project((self.p - self.a) @ self.rot * 1.27 + self.b)
            np.testing.assert_allclose(q[:, :2], goal[:, :2], atol=1.0e-7)
            np.testing.assert_allclose(c.back(q), self.p, atol=1.0e-8)
            self.assertAlmostEqual(c.focal / c.inverse, 1812.0)
        with self.assertRaises(ValueError):
            rp.transfer(self.c, self.a, self.b, -self.rot, 1.0)

    def test_self_registration(self):
        eyes = np.array([[-22.0, 12.0, 5.0], [23.0, 13.0, 6.0]])
        same = rp.initialize(self.c, self.c["front"], eyes, eyes)
        for k, c in same.items():
            np.testing.assert_allclose(
                c.project(self.p), self.c[k].project(self.p), atol=1.0e-7
            )
        with self.assertRaises(ValueError):
            rp.initialize(self.c, self.c["front"], eyes * 0, eyes)
        with self.assertRaises(ValueError):
            rp.adjust(self.c, self.b, np.zeros(6))

    def test_realignment_in_two_lenses(self):
        # Disturb one shared rig relative to two fixed image planes. Use
        # only their silhouettes and pupils to recover upper-head pixels.
        from scipy.spatial import ConvexHull

        rng = np.random.default_rng(216)
        u = rng.normal(size=(320, 3))
        p = u / np.linalg.norm(u, axis=1, keepdims=True) * [31.0, 43.0, 28.0]
        p = np.vstack([p, [2.0, 4.0, 39.0]])
        tri = np.asarray(ConvexHull(p).simplices, dtype=np.int32)
        eyes = np.array([[-17.0, 11.0, 23.0], [17.0, 11.0, 23.0]])
        names = ("eyeR", "eyeL")
        refs = {}
        for k, c in self.c.items():
            shape = tuple(self.size[::-1])
            from raster import raster

            mask = raster(c.project(p), tri, *self.size)[0] >= 0
            refs[k] = rp.Silhouette(
                mask, 1.0, shape[0] - 40.0, dict(zip(names, c.project(eyes)[:, :2]))
            )
        bad = rp.adjust(
            self.c, eyes.mean(0), np.array([0.8, -1.2, 0.6, 3.0, -4.0, 1.0, 0.4])
        )
        found, fit = rp.fit(bad, refs, p, tri, eyes, iterations=14, eye_weight=0.5)
        for k, c in self.c.items():

            def error(test):
                return np.linalg.norm(
                    test.project(p)[:, :2] - c.project(p)[:, :2], axis=1
                ).mean()

            self.assertGreater(error(bad[k]), 9.0)
            self.assertLess(error(found[k]), 0.85)
        with self.assertRaises(ValueError):
            rp.fit(bad, {}, p, tri, eyes)
