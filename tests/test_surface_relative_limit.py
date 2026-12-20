"""Translation must not change which local bends are limited."""

import unittest
import numpy as np
from tests.test_surface_rim_transport import patch
from depth.shell.turns import bends
from relative_limit import limit


class RelativeLimit(unittest.TestCase):
    def test_limit_has_no_stationary_world_frame(self):
        for size in (0.03, 1.0, 62.5):
            v, t = patch(31, 0.0)
            v *= size
            peak = np.zeros_like(v)
            peak[len(v) // 2, 2] = 8.0 * size
            translation = np.array([0.5, -1.0, 25.0]) * size
            a, n = limit(v, t, peak, angle=70.0, spread=5)
            b, m = limit(v, t, peak + translation, angle=70.0, spread=5)
            self.assertEqual(n, m)
            self.assertGreater(m, 0)
            self.assertGreater(float(bends(v + b, t).min()), np.cos(np.radians(70)))
            np.testing.assert_allclose((b - translation) / size, a / size, atol=2.0e-5)

    def test_nearby_layer_is_not_part_of_the_solve(self):
        v, t = patch(31, 0.0)
        extra = v.copy()
        extra[:, 2] += 0.002
        tri = np.vstack([t, t + len(v)])
        desired = np.broadcast_to([0.0, 0.0, 25.0], (len(v) * 2, 3)).copy()
        desired[len(v) // 2, 2] += 8.0
        desired[len(v) :] = [4.0, 2.0, -3.0]
        out, active = limit(np.vstack([v, extra]), tri, desired, angle=70.0, spread=5)
        self.assertGreater(active, 0)
        np.testing.assert_array_equal(out[len(v) :], desired[len(v) :])
        np.testing.assert_array_equal(out[0], desired[0])

    def test_ordinary_tilt_is_unchanged(self):
        v, t = patch(31, 0.0)
        d = np.zeros_like(v)
        d[:, 2] = 2.0 + 0.3 * v[:, 1] + 0.2 * v[:, 0]
        np.testing.assert_array_equal(limit(v, t, d)[0], d)
