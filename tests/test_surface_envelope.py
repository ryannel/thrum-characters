"""Bounds from silhouettes and relative internal layers at any body scale."""

import unittest
import numpy as np
from tests.test_surface_finish import barrel, plate
from envelope import refine, crossing, outer_pressure
from depth.registration import distance


class TestEnvelope(unittest.TestCase):
    def test_correct_edge_does_not_move(self):
        v, t = barrel()
        views = [plate(str(a), 1.0, a, v, t) for a in (0, -90, 90, 180)]
        delta, _ = refine(v, t, views, 1.0)
        np.testing.assert_array_equal(delta, 0.0)

    def test_changed_width_at_three_scales(self):
        v, t = barrel()
        for k in (0.945, 1.055):
            previous = None
            for scale in (0.01, 1.0, 120.0):
                x = v * scale
                y = x * [k, 1.0, 1.0]
                views = [plate(str(a), scale, a, y, t) for a in (0, 90, -90, 180)]
                delta, _ = refine(x, t, views, scale)
                motion = delta / scale
                self.assertGreater(
                    np.sign(k - 1) * motion[v[:, 0] > 0.62, 0].mean(), 0.013
                )
                self.assertLess(float(np.max(abs(motion[abs(v[:, 0]) < 0.15]))), 0.01)
                if previous is not None:
                    np.testing.assert_allclose(motion, previous, atol=0.0002)
                previous = motion

    def test_interior_and_invisible_layers(self):
        y, x = np.mgrid[:80, :80]
        sdf = distance(x >= 39.0)
        # Different layers sharing a ray see the same empty space.
        p = np.array([[36.0, 40.0], [36.0, 40.0], [46.0, 40.0]], "f")
        a, b, w = outer_pressure(p, sdf, 100.0, width=0.012, slack=0.0, clip=0.15)
        self.assertAlmostEqual(a[0, 0], 1.0, places=5)
        self.assertEqual(b[0], b[1])
        self.assertGreater(w[0] * b[0], 0.02)
        self.assertEqual(w[2] * b[2], 0.0)
        _, change, _ = outer_pressure(
            p, sdf, 100.0, width=0.012, slack=0.0, clip=0.15, rendered=sdf
        )
        np.testing.assert_array_equal(change, 0.0)

    def test_internal_step_measures_position_across_offsets_and_rejects_bad_data(self):
        p = np.array([[39.5, 26], [38.5, 30]], "f")
        a = np.array([[1.0, 0.0], [1.0, 0.0]], "f")
        z = np.zeros((80, 80), "f")
        z[:, :45] = 2.0
        valid = z >= 0.0

        def observe(image, mask=valid):
            return crossing(
                p,
                a,
                image,
                mask,
                100.0,
                np.array([2.0, 2.0]),
                radius=0.014,
                reach=0.142,
                accept=0.54,
            )

        for img in (z, z + 20.0, z - 20.0):
            offset, weight = observe(img)
            np.testing.assert_allclose(offset, [0.05, 0.06], atol=0.0002)
            self.assertTrue(np.all(weight > 0.9))
        # The opposing edge and a continuous slope get no vote.
        for img in (-z, np.tile(np.arange(80)[::-1], (80, 1))):
            np.testing.assert_array_equal(observe(img)[1], 0.0)
        missing = valid.copy()
        missing[:, 44] = False
        np.testing.assert_array_equal(observe(z, missing)[1], 0.0)
