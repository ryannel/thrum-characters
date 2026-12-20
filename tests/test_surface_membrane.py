"""Known surfaces for multiview width, bending and motion constraints."""

import unittest
import numpy as np
from tests.test_surface_finish import barrel, plate
from depth.shell.surface import normals
from membrane import assemble, integrate, refine
from coherence import support, choose


class TestMembrane(unittest.TestCase):
    def test_signed_changes_and_owner(self):
        a = np.array([[0.2, 0.0, 0.0]] * 3)
        b = np.array([[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [-0.2, 0.0, 0.0]])
        np.testing.assert_array_equal(support(a, b), [1.0, 0.0, 0.0])
        score = np.array([[0.2, 0.1], [0.0, 0.0], [0.5, 0.5]])
        np.testing.assert_allclose(
            choose(score, 2.0), [[1.0, 0.25], [0.0, 0.0], [1.0, 1.0]]
        )

    def test_symmetry_positive_energy_and_internal_force(self):
        x, t = barrel(12, 9)
        x = x.astype("f")
        n = normals(x, t)
        w = np.ones(len(x), "f")
        rows = np.zeros((len(x), 9), "f")
        rows[:, :3] = 0.7
        K, rhs, _ = assemble(
            x,
            t,
            n,
            np.roll(n, 1, axis=0),
            w,
            rows,
            reach=0.14,
            stretch=0.08,
            rotation=0.67,
        )
        np.testing.assert_allclose(K.toarray(), K.toarray().T, atol=2.0e-6)
        np.testing.assert_allclose(rhs.sum(0), 0.0, atol=2.0e-6)
        self.assertGreater(float(np.linalg.eigvalsh(K.toarray())[0]), 0.0)

    def test_translate_together_instead_of_splitting_opposing_sides(self):
        x, t = barrel(23, 12)
        n = normals(x, t)
        rows = np.zeros((len(x), 9), "f")
        rows[:, :3] = 1.0
        rows[:, 6:] = [0.02, -0.01, 0.03]
        move, _ = integrate(
            x, t, n, n, np.ones(len(x)), rows, 1.0, limit=3.0, precision=1.0e-6
        )
        np.testing.assert_allclose(move, rows[:, 6:], atol=5.0e-6)

    def test_known_camera_surface_is_a_fixed_point(self):
        v, t = barrel(40, 18)
        sensors = [plate(str(a), 1.0, a, v, t) for a in [0, -90, 90, 180]]
        dx, log = refine(v, t, sensors, 1.0)
        self.assertLess(float(np.max(abs(dx))), 2.0e-8)
        self.assertTrue(log["converged"])

    def test_one_sided_displacement_at_three_scales(self):
        v, t = barrel(40, 18)
        p = np.exp(-(v[:, 1] ** 2 + v[:, 0] ** 2) * 13.0) * (v[:, 2] > 0.0)
        reference = None
        for scale in [0.025, 1.0, 130.0]:
            x = v * scale
            y = x.copy()
            y[:, 2] += p * scale * 0.054
            views = [plate(str(a), scale, a, y, t) for a in (0, -90, 90, 180)]
            upd, report = refine(
                x,
                t,
                views,
                scale,
                positions={"motion": {"spacing": 0.023, "flow": 0.0, "depth": 0.33}},
            )
            self.assertTrue(report["converged"])
            self.assertGreater(float(np.min(upd[p > 0.81, 2]) / scale), 0.029)
            self.assertLess(float(np.max(abs(upd[v[:, 2] < -0.55])) / scale), 0.00001)
            if reference is not None:
                np.testing.assert_allclose(upd / scale, reference, atol=0.00002)
            reference = upd / scale
