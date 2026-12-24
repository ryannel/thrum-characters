"""Known pinholes and genuine view changes, including missing observations."""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.camera_test import CameraTest


class Calibration(unittest.TestCase):
    def setUp(self):
        self.keys = ("fixed", "tilt", "three", "side")
        self.s = {k: (2048, 2560) for k in self.keys}
        self.r = dict(
            zip(
                self.keys,
                [
                    (0.0, 0.0, 0.0),
                    (0.0, -23.0, 0.0),
                    (40.0, -2.0, 0.0),
                    (-72.0, -4.0, 0.0),
                ],
                strict=True,
            )
        )
        self.uv = dict(
            zip(
                self.keys,
                [(1020.0, 864.0), (1023.0, 662.0), (1450.0, 844.0), (543.0, 882.0)],
                strict=True,
            )
        )
        self.test = CameraTest(self.s, self.r, self.uv, 6.6, 6500)
        rng = np.random.default_rng(42)
        self.track = rng.uniform([-43, -74, -61], [43, 26, 13], (34, 3))
        self.nominal = self.test.lenses(self.test.base)

    def xy(self, cam):
        return {
            k: {
                str(i): p
                for i, p in enumerate(c.project(self.track)[:, :2])
                if k != "side" or i % 3 != 1
            }
            for k, c in cam.items()
        }

    def test_exact(self):
        points = self.xy(self.nominal)
        c, info = self.test.calibrate(points)
        self.assertEqual(info["bounds"], 0)
        r = self.test.score(points, c)
        self.assertLess(r["total"]["max"], 1.0e-5)
        self.assertEqual(r["total"]["n"], 125)
        for k, r in c.items():
            np.testing.assert_allclose(
                r.project(np.zeros(3))[:2], self.uv[k], atol=1.0e-6
            )

    def test_pose_error_with_unseen_points(self):
        model = self.test.base.copy()
        model[2, :3] += np.deg2rad([4.0, 1.0, -0.7])
        model[1, 4:] += [11.0, -6.0]
        model[3, 3] += 0.12
        obs = self.xy(self.test.lenses(model))
        a = {k: {j: v for j, v in m.items() if int(j) < 24} for k, m in obs.items()}
        b = {k: {j: v for j, v in m.items() if int(j) >= 24} for k, m in obs.items()}
        c, _ = self.test.calibrate(a)
        before = self.test.score(b, self.nominal)["total"]["rms"]
        after = self.test.score(b, c)["total"]["rms"]
        self.assertGreater(before, 5.0)
        self.assertLess(after, 0.8)
        obs["three"]["25"] += np.array([-26.0, +20.0])
        trial = self.test.score(b, c)
        self.assertGreater(trial["by_point"]["25"]["rms"], 8.0)
        self.assertLess(trial["by_point"]["30"]["rms"], 1.5)

    def test_bad_evidence(self):
        obs = self.xy(self.nominal)
        self.assertRaises(ValueError, self.test.calibrate, obs, {"no": 1.0})
        self.assertRaises(ValueError, self.test.calibrate, obs, {"1": 0.0})
        obs["tilt"] = {}
        self.assertRaises(ValueError, self.test.calibrate, obs)
        self.assertRaises(
            ValueError,
            CameraTest,
            self.s,
            {k: [0, 0, 0] for k in self.keys},
            self.uv,
            6.6,
            6500.0,
        )
        obs = self.xy(self.nominal)
        obs["fixed"]["1"][1] = np.inf
        self.assertRaises(ValueError, self.test.calibrate, obs)


if __name__ == "__main__":
    unittest.main()
