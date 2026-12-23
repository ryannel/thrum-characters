"""Observations of synthetic geometry only. All tests run without private captures."""

import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.orbit import Camera, rotate, project
from harness.patch import around, crop_transform, surface_frame, track, patch
from harness.digits import fit_hands, Observation, PARENT
from base import unit


def sensor():
    region = np.zeros((600, 400), bool)
    region[60:541, 111:276] = True
    return Camera(
        "frame", dict(mask=region, pose=np.zeros((4, 3)), angle=[0.0, 0.0]), 1.68
    )


class Cropped(unittest.TestCase):
    def test_pixel_centres(self):
        ob = sensor()
        centre, pitch = crop_transform(ob, [36, 84, 436, 684], [800, 1200], [100, 150])
        xyz = np.array([[0.2, 1.31, -0.1], [0.0, 1.6, 0.01]])
        pixels = ob.raw(xyz, ob.init)[:, :2]
        native = (pixels + 0.5) * 2
        expected = (native - [36, 84]) / 4 - 0.5
        actual = centre + ob.metric(pixels) / [pitch, -pitch]
        np.testing.assert_allclose(actual, expected)
        with self.assertRaises(ValueError):
            crop_transform(ob, [36, 84, 436, 684], [800, 1200], [100, 132])

    def test_reprojection_about_pivot(self):
        c = np.array([0.02, -0.04, 1.08, -47.0, 8.0, 3.2, 0.26])
        z = np.array([0.17, 1.0, 0.078])
        shift = np.array([0.011, -0.008, 0.21, -0.34, 0.1, 0.047])
        v = z + np.array([[0.02, 0.08, 0.07], [-0.04, 0.02, -0.04], [0.0, 0.0, 0.0]])
        R = rotate(c[None])[0]
        Q = Rotation.from_rotvec(shift[2:5]).as_matrix()
        p0 = (v - z) @ (R.T @ Q @ R).T + z
        base = project(p0[None], c[None], 1.68)[0][0]
        expected = base[-1] + shift[:2] + (base - base[-1]) * np.exp(shift[5])
        cam, disp = around(c, z, shift, 1.68)
        actual = project((v + disp)[None], cam[None], 1.68)[0][0]
        np.testing.assert_allclose(actual, expected, atol=1.0e-12)

    def test_pullback_rotation(self):
        v = np.array([[0.0, 0.0, 0.0], [1, 0, 0], [1, 1, 0], [0.0, 1.0, 0.0]])
        q = np.array([[0, 1, 2, 3]])
        Q = Rotation.from_rotvec([0.31, -0.2, 1.65]).as_matrix()
        A = surface_frame(v, v @ Q.T + [1.0, 2.0, 3.0], q)
        np.testing.assert_allclose(A, np.broadcast_to(Q.T, A.shape), atol=1.0e-12)
        np.testing.assert_allclose(np.linalg.det(A), 1.0)

    def test_contour_flow(self):
        ob = sensor()
        rgb = np.full((600, 400, 3), 235, "u1")
        rgb[ob.mask] = [208, 181, 137]
        s = patch(
            ob,
            ob.init,
            dict(
                box=[0, 0, 400, 600],
                size=[400, 600],
                rgb=rgb,
                normal=np.broadcast_to(np.float32([0, 0, 1]), (600, 400, 3)),
                z=np.ones((600, 400)),
            ),
        )
        x, y = np.meshgrid(np.linspace(111, 275, 14), np.linspace(540, 60, 35))
        v = np.c_[ob.metric(np.c_[x.ravel(), y.ravel()]), np.zeros(x.size)] + [
            0.007,
            0.84,
            0.0,
        ]
        a = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
        q = a[:, None] + [0, 1, 15, 14]
        delta, residual = track(s, v, q, np.ones(len(v)), np.zeros(3), radius=0.16)
        self.assertLess(float(np.median(delta[:, 0])), -0.00015)
        self.assertLess(residual[-1], residual[0])
        np.testing.assert_allclose(delta[:, 2], 0.0)


class JointGraph(unittest.TestCase):
    def test_both_hands_consistency(self):
        ob = sensor()
        pts = [[0.23, 0.86, 0.025]]
        for k in range(5):
            for j in range(4):
                pts.append(
                    [
                        0.25 + 0.020 * (2 - k) + 0.005 * j,
                        0.78 - 0.024 * j,
                        0.034 + 0.002 * k,
                    ]
                )
        left = np.array(pts)
        rest = np.stack([left, left * [-1.0, 1.0, 1.0]])
        data = []
        for i, k in enumerate(["Left", "Right"]):
            t = rest[i].copy()
            t[4::4] -= unit(t[4::4] - t[3::4]) * 0.0055
            for yaw in (0.0, -37.0, 159.0):
                c = ob.init.copy()
                c[3] = yaw
                data.append(Observation(k, ob, c, ob.raw(t, c), 3))
        points, poses, residual = fit_hands(rest, data)
        np.testing.assert_allclose(points, rest, atol=1.0e-8)
        self.assertLess(residual[-1], 1.0e-5)
        np.testing.assert_array_equal(PARENT[::4], 0)
        np.testing.assert_array_equal(PARENT[3::4], [3, 7, 11, 15, 19])


class SurfaceTexture(unittest.TestCase):
    def test_select_lines_without_colour_or_oriented_light(self):
        from harness.furrows import lines

        y, x = np.indices((193, 193))
        mask = (x > 10) & (x < 182)
        control = np.broadcast_to(np.float32([161, 125, 108]), (193, 193, 3))
        field = lines(control, mask, 0.20)
        self.assertLess(float(abs(field).max()), 1.0e-5)
        r = (y - 92.0) / 2.6
        rgb = control * (1.0 - 0.26 * np.exp(-0.5 * r * r))[:, :, None]
        height = lines(rgb, mask, 0.20)
        self.assertLess(float(height[92, 96]), -0.06)
        self.assertLess(float(abs(height[:40]).max()), 0.003)
        self.assertEqual(float(abs(height[:, :10]).max()), 0.0)
        darker = lines(0.65 * rgb, mask, 0.20)
        np.testing.assert_allclose(height, darker, atol=0.0002)
        with self.assertRaises(ValueError):
            lines(rgb, mask, -1.0)

    def test_rigid_nail_correction(self):
        from harness.digits import preserve_caps

        pts = np.zeros((21, 3))
        for i, k in enumerate(range(4, 21, 4)):
            pts[k] = [0.045 * i, 0.1, 0.025]
            pts[k - 1] = [0.045 * i, 0.13, 0.025]
        samples = (
            np.random.default_rng(16).normal(size=(5, 25, 3)) * 0.0023 + pts[4::4, None]
        )
        ref = samples.reshape(-1, 3)
        moved = ref * np.array([1.1, 0.9, 0.95]) + [0.002, 0.003, 0.001]
        actual = preserve_caps(ref, moved, pts).reshape(5, -1, 3)

        def distances(a):
            return np.linalg.norm(a[:, 1:] - a[:, :-1], axis=2)

        np.testing.assert_allclose(distances(samples), distances(actual), atol=1.0e-10)


if __name__ == "__main__":
    unittest.main()
