"""Cause controls. Moving lips cannot calibrate the camera of a still head."""

import sys
import unittest
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.stage import apply
from inspection.frame_evidence import Features, alignment, fixed_band, edge_difference


class FrameEvidence(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.p = self.rng.uniform(120.0, 970.0, (400, 2))
        self.site = np.array([454.0, 1270.0])
        self.M = np.array([[0.99, -0.01, 12.0], [0.01, 0.99, -2.0]])

    def test_motion_and_outliers(self):
        q = apply(self.M, self.p)
        q += self.rng.normal(0, 0.35, q.shape)
        q[:60] += 40.0
        info = alignment(self.p, q, self.site)
        self.assertTrue(info["reliable"])
        np.testing.assert_allclose(
            apply(np.asarray(info["matrix"]), apply(self.M, self.site)),
            self.site,
            atol=0.28,
        )
        self.assertGreater(info["held_inliers"], 65)
        self.assertLess(max(info["split_site_px"]), 1.0)
        self.assertLess(info["inliers"], 300)

    def test_no_consensus_and_narrow_baselines(self):
        self.assertFalse(alignment(self.p, self.p[::-1], self.site)["reliable"])
        for x in [
            self.p * 0.1,
            self.p[:5],
            self.p[:0],
            np.repeat(self.p[:4], 60, axis=0),
        ]:
            self.assertFalse(alignment(x, x, self.site)["reliable"])
        self.assertFalse(alignment(self.p, self.p * 1.3, self.site)["reliable"])
        self.assertRaises(ValueError, alignment, self.p, self.p[:-1], self.site)

    def test_edge_movement_and_occlusion(self):
        for pitch in [0.16, 0.095]:

            def tooth(y):
                rgb = np.full((220, 250, 3), 145, np.uint8)
                rgb[:y, 49:200] = 194
                rgb[y : y + 52, 49:200] = 37
                return fixed_band(rgb, (125, 67), pitch)

            for a, b in zip(tooth(121), tooth(98), strict=True):
                self.assertTrue(a["reliable"] and b["reliable"])
                self.assertAlmostEqual(a["edge"] - b["edge"], 23.0, places=2)
            v = np.zeros((220, 250, 3), np.uint8)
            self.assertTrue(
                all(x["edge"] is None for x in fixed_band(v, (125, 67), pitch))
            )
            v[:68] = 190
            v[85:150] = 190
            self.assertFalse(
                any(x.get("reliable") for x in fixed_band(v, (125, 67), pitch))
            )
            self.assertRaises(ValueError, fixed_band, v, (0, 0), pitch)

    def test_drift_requires_supported_controls(self):
        def sample(x, y):
            hits = [dict(reliable=True, edge=i) for i in [x, y]]
            return dict(
                hits=hits,
                repeat={k: hits for k in ("width1.8", "width3.8", "translation")},
                origin=[55, 3],
            )

        def flag(x, y, g=1.5):
            support = dict(reliable=True, split_site_px=[2.0, g])
            return edge_difference(sample(30.0, 31.0), sample(x, y), support, 0.15)[
                "status"
            ]

        self.assertEqual(flag(5.0, 6.0), "drift")
        self.assertEqual(flag(60.0, 62.0), "drift")
        self.assertEqual(flag(5.0, 32.0), "weak")
        self.assertEqual(flag(29.0, 34.0), "within")
        self.assertEqual(flag(4.0, 6.0, 13.0), "weak")
        self.assertEqual(edge_difference({}, {}, {}, 0.15)["status"], "weak")
        a = sample(5, 6)
        del a["repeat"]["translation"]
        self.assertEqual(
            edge_difference(
                sample(18, 19), a, dict(reliable=True, split_site_px=[1, 1]), 0.16
            )["status"],
            "weak",
        )

    def test_pixels(self):
        a = (self.rng.random((620, 680)) * 255).astype("B")
        v = np.repeat(a[:, :, None], 3, axis=-1)
        w = cv2.warpAffine(v, self.M, (680, 620))
        # The lower part moves independently. Exclude it before estimating.
        w[395:] = np.roll(w[395:], 65, axis=1)
        p, q = Features.measure(v).mutual(Features.measure(w))
        use = (p[:, 1] < 360) & (p[:, 0] > 20)
        site = np.array([345.0, 533.0])
        t = alignment(p[use], q[use], site)
        self.assertTrue(t["reliable"])
        np.testing.assert_allclose(
            apply(np.asarray(t["matrix"]), apply(self.M, site)), site, atol=0.25
        )
        b = Features.measure(v * 0)
        self.assertEqual(len(b.mutual(b)[0]), 0)
        self.assertRaises(ValueError, Features.measure, v.astype(float))
        self.assertRaises(ValueError, Features, np.ones((4, 2)), np.zeros((4, 3)))

    def test_from_expression_to_neutral_through_smile(self):
        from inspection.frame_evidence import through_fixed

        # Both maps go TO the same fixed image. The rotations, scales and
        # translations differ, so swapping multiplication order also fails.
        q = cv2.getRotationMatrix2D((421.0, 861.0), 9.3, 0.96)
        pu = apply(through_fixed(q, self.M), self.p)
        np.testing.assert_allclose(
            apply(self.M, pu), apply(q, self.p), rtol=0, atol=1.0e-9
        )
        np.testing.assert_allclose(
            apply(through_fixed(self.M, q), pu), self.p, rtol=0, atol=1.0e-9
        )
        same = through_fixed(q, q)
        np.testing.assert_allclose(same, np.eye(2, 3), rtol=0, atol=1.0e-9)
        for bad in [q * 0.0, q * np.nan, q[:, :2]]:
            with self.assertRaises(ValueError):
                through_fixed(bad, self.M)
            with self.assertRaises(ValueError):
                through_fixed(q, bad)


if __name__ == "__main__":
    unittest.main()
