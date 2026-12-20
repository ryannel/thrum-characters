"""An incoming sensor must repay a contact error without opening a new crack."""

import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
from tests.test_depth_accumulate import setup
from depth.accumulate import extend, lock
from depth.junction import _correction, settle
from depth.section import raster_camera


class JunctionTests(unittest.TestCase):
    def test_patch_recovers_a_plane_without_flattening_a_measured_step(self):
        reference = None
        for size in (0.25, 1.0, 4.0):
            _, _, cam, mask, field, normal = setup(size)
            _, x = np.indices(mask.shape)
            first = mask & (x < 32)
            extra = mask & ~first
            prior = field.copy()
            prior[~first] = -1.0e4

            def contact(gap):
                data = field.copy()
                data[extra] += gap * size
                bad = data.copy()
                bad[extra] += 0.25 * size
                return _correction(
                    cam, bad, normal, prior, data, normal, extra, extra, first, 64.0 * size
                )

            smooth = contact(0)
            seam = extra & (x == 32)
            # Every sample moves toward the plane. No ringing or scale drift.
            self.assertTrue(np.all((-0.25 < smooth[seam] / size) & (smooth[seam] < 0)))
            if reference is None:
                reference = smooth / size
            np.testing.assert_allclose(smooth / size, reference, atol=1.0e-6)
            step = contact(5)
            self.assertLess(float(np.max(abs(step[seam] / size))), 0.005)
            np.testing.assert_array_equal(smooth[~extra], 0.0)

    def test_previous_geometry_and_observed_rays_survive_roundtrip(self):
        for perspective in (True, False):
            base, views, cam, patch, field, n = setup(cone=perspective)
            first = views[0][1]
            history = lock(first, base, views)
            with redirect_stdout(StringIO()):
                sol = extend(first, cam, base, views, patch, field, n, 8.0, len(base[1]))
                new = settle(first, cam, base, sol, history, len(base[1]), patch, field, n, 8.0)
            for a, b in zip(base, new, strict=True):
                np.testing.assert_array_equal(a, b[: len(a)])
            for obs in history.locks:
                q, t, _ = new
                _, _, depth = raster_camera(
                    obs.camera, obs.camera.project(first.unproject(q)), t, *patch.shape[::-1]
                )
                np.testing.assert_array_equal(depth, obs.depth)

            def hits(surface):
                q, t, _ = surface
                return (
                    raster_camera(cam, cam.project(first.unproject(q)), t, *patch.shape[::-1])[0]
                    >= 0
                )

            self.assertFalse((hits(sol) & ~hits(new)).any())


if __name__ == "__main__":
    unittest.main()
