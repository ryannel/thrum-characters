"""Small independent images and occluding rigid plates with known labels."""

from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.enamel_evidence import Rays, pixels, field, shift, minimum
from harness.stage import Lens
from harness.visible_arch import Exposure, ArchFrame, fit, changes
from raster import raster


class MaterialEvidence(unittest.TestCase):
    def setUp(self):
        self.z = np.zeros((8, 13), np.int16)
        self.z[2:5, 3:5] = -1
        self.z[2:6, 5:7] = 1
        self.z[3:7, 9] = 2
        self.mask = self.z != 0
        self.obs = Rays(self.mask, self.z, ~self.mask)

    def test_compare_absent_and_wrong(self):
        q = self.z.copy()
        q[3, 4] = 0
        q[5, 5] = -1
        q[0, 0] = 2
        r = self.obs.compare(q)
        self.assertEqual(
            (r["absent"], r["wrong"], r["other"], r["intrusion"]), (1, 2, 1, 1)
        )
        self.assertAlmostEqual(self.obs.loss(q), 4 / 18)
        self.assertAlmostEqual(self.obs.loss(q, 0.0), 2 / 18)

    def test_disputed_negative_and_unassigned(self):
        ids = self.z.copy()
        ids[2, 2] = -1
        ids[2, 3] = 0
        probable = self.mask.copy()
        probable[0, 5] = True
        a = pixels(self.mask, ids, ~self.mask, probable, guard=1)
        self.assertFalse(a.excluded[1, 2])
        self.assertFalse(a.excluded[1, 5])
        self.assertTrue(a.excluded[0, 0])
        self.assertTrue(a.positive[2, 3])
        self.assertEqual(a.labels[2, 2], 0)
        self.assertEqual(a.labels[2, 3], 0)

    def test_all_shifts_and_image_borders(self):
        for dx, dy in [(0, 0), (2, -2), (-2, 1)]:
            p = shift(self.z, dx, dy)
            grid = field(self.obs, p, 3, importance=1.5, outside=0.24)
            for i, j in np.ndindex(grid.shape):
                self.assertAlmostEqual(
                    grid[i, j], self.obs.loss(shift(p, j - 3, i - 3), 1.5, 0.24)
                )
            self.assertEqual(minimum(grid), (-dx, -dy))
        self.assertFalse(shift(self.z, 0, -13).any())
        self.assertEqual(shift(self.z, 4, 0)[:, :4].sum(), 0)
        self.assertEqual(minimum(np.ones((9, 9))), (0, 0))

    def test_unknowns_make_no_demand(self):
        obs = Rays(self.mask, self.z * 0, np.zeros_like(self.mask))
        q = self.z.copy()
        q[1, :] = -5
        self.assertEqual(obs.loss(q), 0)
        self.assertEqual(minimum(field(obs, q, 3)), (0, 0))

    def test_invalid_claims(self):
        for a, b, c in [
            (self.mask, self.z, self.mask),
            (~self.mask, self.z, self.mask),
            (self.mask, self.z * 5, ~self.mask),
            (self.mask, self.z + 0.0, ~self.mask),
        ]:
            with self.assertRaises(ValueError):
                Rays(a, b, c)
        with self.assertRaises(ValueError):
            minimum(np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            field(self.obs, self.z, 0)


class View:
    shape = (124, 96)

    def __init__(self, yaw=0, inv=0):
        self.lens = Lens(
            np.array(self.shape),
            Rotation.from_euler("y", yaw, degrees=True).as_matrix(),
            np.zeros(3),
            6.25,
            np.array([61.5, 47.5]),
            inv,
        )

    def project(self, v):
        q = self.lens.project(v)
        q[:, 2] /= 1 - self.lens.inverse * q[:, 2]
        return q

    def differential(self, v):
        return self.lens.differential(v)

    def labels(self, v, t, key):
        h, _, _ = raster(self.project(v), t, *self.shape)
        return np.where(h >= 0, key[h], 0)


class VisibleArch(unittest.TestCase):
    def setUp(self):
        p = np.array([[-3, -4, 0], [3, -4, 0], [3, 4, 0], [-3, 4, 0]], float)
        # The right crown occludes part of the one on the left.
        self.v = np.vstack((p + [-2.0, 0.0, 0.0], p + [2.0, 0.0, 1.4]))
        self.t = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
        self.ids = np.array([-1, -1, 1, 1])
        self.frame = View()
        self.q = self.frame.labels(self.v, self.t, self.ids)
        self.obs = Rays(self.q != 0, self.q, self.q == 0)

    def test_exact_and_perturbed(self):
        r = Exposure.from_rays(self.frame, self.obs)
        self.assertEqual(r.energy(self.q), 0.0)
        q = shift(self.q, 3, -4)
        self.assertAlmostEqual(r.energy(q), self.obs.loss(q))
        r = Exposure.from_rays(self.frame, self.obs, identity=0.0, exclusion=0.5)
        self.assertAlmostEqual(r.energy(q), self.obs.loss(q, 0.0, 0.5))

    def test_neighbour_occludes_desired_tooth(self):
        mask = np.zeros_like(self.q, bool)
        mask[47, 56] = True
        self.assertEqual(self.q[47, 56], 1)
        r = Exposure.from_rays(self.frame, Rays(mask, -mask.astype(int), ~mask & mask))
        B = np.zeros((8, 3, 2))
        B[:4, 0, 0] = 1.0
        B[4:, 0, 1] = 1.0
        A, b, loss, ignored = r.equations(self.v, self.t, self.ids, B)
        self.assertEqual(ignored, 0)
        self.assertEqual(loss, 1.0)
        self.assertEqual(A[0, 0], 0.0)
        self.assertGreater(A[1, 1], 0.0)
        self.assertGreater(b[1], 0.0)

    def test_unsupported_stays_counted(self):
        r = Exposure.from_rays(self.frame, self.obs)
        m = ArchFrame(self.v, self.t, self.ids)
        A, b, loss, n = r.equations(
            self.v + [120.0, 0.0, 0.0], self.t, self.ids, m.derivative(m.coefficients())
        )
        self.assertEqual(n, 2 * int((self.q != 0).sum()))
        self.assertFalse(A.any() or b.any())
        self.assertEqual(loss, 2.0)

    def test_contour_adjacency(self):
        p, j, k = changes(np.array([[0, 3, -1], [0, 3, 0]]))
        self.assertEqual(len(p), 5)
        self.assertNotIn((2, 3), set(zip(j, k)))
        np.testing.assert_array_equal(p[0], [0.5, 0])

    def test_translation_recovery(self):
        views = {}
        for y in (-40, 0, 48):
            f = View(y, 1.0 / 60.0)
            k = f.labels(self.v, self.t, self.ids)
            views[y] = Exposure.from_rays(f, Rays(k != 0, k, k == 0))
        m = ArchFrame(self.v + [0.9, -1.2, 0.65], self.t, self.ids, "translation")
        x, r = fit(m, self.t, self.ids, views, iters=24, regular=0.0005)
        self.assertLess(float(np.max(abs(x - self.v))), 0.1)
        self.assertLess(r["history"][r["best"]]["mean"], 0.03)

    def test_geometric_derivative_and_invalid_calibration(self):
        for k in ("arch", "similarity", "rigid", "translation"):
            m = ArchFrame(self.v, self.t, self.ids, k)
            b = m.coefficients()
            np.testing.assert_allclose(m.apply(b), self.v)
            u = np.linspace(-0.8, 1.0, len(b))
            e = 1.0e-5
            np.testing.assert_allclose(
                (m.apply(u * e) - self.v) / e, m.derivative(b) @ u, atol=0.00002
            )
        with self.assertRaises(ValueError):
            ArchFrame(self.v, self.t, abs(self.ids), "arch")
        with self.assertRaises(ValueError):
            Exposure.from_rays(self.frame, self.obs, stride=0)
        with self.assertRaises(ValueError):
            fit(m, self.t, self.ids, {})
