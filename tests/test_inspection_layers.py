import sys
import unittest
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(root / "pipeline"),
    str(root / "proof/98-sculpt"),
    str(root / "proof/83-body"),
]
from inspection.layers import footprints, partition
from inspection.plane import Plane
from inspection.projection import draw
from inspection.visibility import Evidence
from harness.stage import Lens
from harness.mandible import path, lining, Path as Arc


class Visibility(unittest.TestCase):
    def test_isolate_materials(self):
        plane = Plane(np.full(2, 31.5), 0.5, (64, 64), 0.5)
        camera = Lens(
            np.array(plane.size), np.eye(3), np.zeros(3), 2.0, plane.center, 0.001
        )
        v = np.array(
            [
                [-8.0, -10.0, 1.0],
                [9.0, -10.0, 1.0],
                [0, 9.0, 1.0],
                [-3.0, 0.0, 3.0],
                [5, 1, 3],
                [0, -9, 3.0],
            ]
        )
        t = np.array([[0, 1, 2], [3, 4, 5]], "i")
        part = np.array([7, 1])
        im = draw(camera, plane, v, t, part)
        footprint = footprints(
            camera, plane, v, t, part, {"tongue": [7], "absent": [11]}
        )
        expected = footprint["tongue"].copy()
        expected[1:4, 1:4] = True
        expected[48:52, 22:26] = False
        result = partition(
            Evidence(expected, expected, expected, 1.0),
            im.part == 7,
            footprint["tongue"],
            im.part,
            0.5,
        )
        self.assertAlmostEqual(result.stats["displaced"], 9 * 0.25)
        self.assertAlmostEqual(result.stats["excess"], 16 * 0.25)
        self.assertGreater(result.stats["blocked"], 10.0)
        self.assertEqual(result.stats["first_hits"], {"1": result.stats["blocked"]})
        self.assertTrue(
            (result.blocked == ((im.part == 1) & footprint["tongue"] & expected)).all()
        )
        self.assertFalse(footprint["absent"].any())
        self.assertAlmostEqual(
            sum(result.stats[k] for k in ("blocked", "displaced", "visible")),
            result.stats["core"],
        )

    def test_rays_guard(self):
        visible = np.zeros((20, 20), bool)
        visible[5, 5] = True
        expected = np.roll(visible, 1, axis=1)
        estimate = Evidence(expected, expected, expected, 1.0)
        hits = np.ones_like(expected, "B")
        r = partition(estimate, visible, visible, hits, 1.0, 1.0)
        self.assertEqual(r.stats["ambiguous"], 1.0)
        self.assertEqual(r.stats["displaced"], 0.0)
        self.assertEqual(r.stats["excess"], 0.0)
        with self.assertRaises(ValueError):
            partition(estimate, visible, expected, hits, 0.1)
        with self.assertRaises(ValueError):
            partition(estimate, visible, visible, hits * 0, 0.1)
        v = visible & False
        r = partition(estimate, v, v, hits, 0.1, 0.4)
        self.assertEqual(r.stats["displaced"], 0.01)


class Mandible(unittest.TestCase):
    seam = np.array([0.0, 1530.0, 110.0])
    ears = seam + np.array([[70.0, 49.0, -141.0], [-70.0, 49.0, -141.0]])
    inc = seam + np.array([0.1, 1.0, -9.0])

    def test_joint_positions_and_rigid_spacing(self):
        src = path(self.ears, self.seam, self.inc, np.eye(3), 24.0)
        p = np.array([self.inc, self.inc + [18.0, -3.0, -4.0]])
        travel = src.move(self.inc, 1.0) - self.inc
        np.testing.assert_allclose(travel, [0.0, -24.0, -24 * 0.215], atol=1.0e-6)
        np.testing.assert_allclose(src.move(p, 0.0), p)
        self.assertGreater(src.travel[2], 0.0)
        self.assertLess(src.travel[1], 0.0)
        for t in np.arange(0.1, 1.05, 0.1):
            q = src.move(p, t)
            self.assertAlmostEqual(
                np.linalg.norm(q[0] - q[1]), np.linalg.norm(p[0] - p[1])
            )
        local = path(
            self.ears - self.seam, np.zeros(3), self.inc - self.seam, np.eye(3), 24.0
        )
        np.testing.assert_allclose(
            src.move(p, 0.6) - self.seam, local.move(p - self.seam, 0.6), atol=1.0e-6
        )

    def test_lining_changes_frames(self):
        new = path(self.ears, self.seam, self.inc, np.eye(3), 24.0)
        old = Arc(
            self.seam + [0.0, 21.0, -69.0], new.axis, 0.34, np.array([0.0, -2.0, 1.0])
        )
        p = np.array([self.inc, self.inc + [0, 60.0, 0.0]])
        test = old.move(p, 1.0)
        motion = lining(test, self.seam, old, new, 63.0)
        np.testing.assert_allclose((test + motion)[0], new.move(p, 1.0)[0])
        np.testing.assert_allclose(motion[1], 0.0)
        np.testing.assert_allclose(
            lining(test, self.seam, new, new, 63.0), 0.0, atol=1.0e-8
        )
        with self.assertRaises(ValueError):
            path(self.ears, self.seam, self.inc, np.eye(3), 82.0)
        with self.assertRaises(ValueError):
            path(self.ears, self.seam, self.inc, np.eye(3) * 0.1, 24.0)
