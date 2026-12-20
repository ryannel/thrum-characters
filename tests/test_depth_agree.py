"""Cross-camera adjudication and conservation when a new view is attached."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
import numpy as np
from tests.test_depth_reconcile import fixture
from tests.test_depth_accumulate import setup
from depth.agree import agree
from depth.accumulate import extend, project
from depth.pose_support import improves, refine


class SurfaceAgreement(unittest.TestCase):
    def test_uniform_surface_stays_fixed_and_a_false_ridge_recovers(self):
        for size in (0.25, 1.0, 4.0):
            p = fixture(size)
            before = p.q.copy()
            z = p.z.copy()
            np.testing.assert_array_equal(agree(p, p.z), z)
            y, x = np.indices(z.shape)
            fault = z + np.float32(
                size * 3.0 * np.exp(-0.5 * ((x - 28.0) ** 2 + (y - 28.0) ** 2) / 20.0)
            )
            fixed = agree(p, fault)
            self.assertLess(float(np.max(abs(fixed - z))), float(np.max(abs(fault - z))))
            np.testing.assert_array_equal(p.q, before)
            np.testing.assert_array_equal(p.z, z)

    def test_no_score_can_hide_lost_support(self):
        initial = dict(error=1.5, unreachable=3, outside=20)
        self.assertFalse(improves(initial, initial))
        self.assertTrue(improves(initial, dict(initial, error=1.4)))
        for k in ("unreachable", "outside"):
            self.assertFalse(improves(initial, {**initial, "error": 0.0, k: initial[k] + 1}))

    def test_pure_disocclusion_is_insufficient_for_pose(self):
        before, views, cam, patch, field, n = setup()
        pose, reason = refine(views[0][1], before, views, cam, patch, n, field, 8.0)
        self.assertIs(pose, cam)
        self.assertLess(reason["pairs"], 8)

    def test_interval_relaxation_preserves_a_measured_plane_at_body_scale(self):
        for size in (0.25, 1.0, 4.0):
            for cone in (True, False):
                base, views, cam, mask, z, n = setup(size, cone)
                first = views[0][1]
                before = tuple(v.copy() for v in base)
                with redirect_stdout(StringIO()):
                    after = extend(
                        first, cam, base, views, mask, z, n, 8.0 * size, len(base[1]), tangents=True
                    )
                for a, b in zip(before, after, strict=True):
                    np.testing.assert_array_equal(a, b[: len(a)])
                for key, camera, domain in views:
                    for m0, m1 in zip(
                        project(first, camera, base, domain),
                        project(first, camera, after, domain),
                        strict=True,
                    ):
                        np.testing.assert_array_equal(m0, m1, err_msg=key)
                ok, d, _ = project(first, cam, after, mask)
                inside = mask.copy()
                inside[:20] = False
                inside[27:] = False
                inside[:, :25] = False
                inside[:, 40:] = False
                self.assertTrue(ok[inside].all())
                np.testing.assert_allclose(d[inside], z[inside], rtol=0.0, atol=2.0e-5 * size)


if __name__ == "__main__":
    unittest.main()
