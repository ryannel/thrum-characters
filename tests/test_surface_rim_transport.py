"""An unrelated surface across a tiny gap must not inherit contour motion."""

from pathlib import Path
import sys
import unittest
import numpy as np
from dataclasses import replace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "pipeline"),
    str(ROOT / "proof/80-surface"),
    str(ROOT / ".cache/surface80/deps"),
]
from depth.section import raster_camera
from depth.shell.field import Exposure
from depth.camera import Camera
from rim_transport import recover, diffuse, records


def patch(side, height):
    i = np.arange(side * side).reshape(side, side)
    y, x = np.mgrid[:side, :side] - (side - 1.0) / 2.0
    points = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, height)])
    a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
    faces = np.vstack(
        [np.stack([a, b, c], -1).reshape(-1, 3), np.stack([c, d, a], -1).reshape(-1, 3)]
    )
    return points, faces.astype("i")


def scene(mx=3.0, my=0.0, scale=1.0):
    v, t = patch(31, 10.0)
    a, b = patch(61, 0.0)
    n = len(v)
    t = np.concatenate([t, b + n])
    v = np.float32(np.vstack([v, a]) * scale)
    measured = v.copy()
    measured[:n, :2] += np.array([mx, my]) * scale
    c = Camera(np.eye(3), 2.0 / scale, [80.3, 80.3, 0.0])
    f, bc, z = raster_camera(
        c, np.float32(c.project(measured)), t, 161, 161, exterior_only=True
    )
    mask = f >= 0
    e = Exposure("single", c, mask, z, np.zeros((*z.shape, 3)), mask)
    return v, t, n, e


class TestIntrinsicMotion(unittest.TestCase):
    def test_exact_input(self):
        v, t, n, e = scene(0.0)
        x, r = recover(v, t, [e], 30.0)
        self.assertIn("single", r["views"])
        np.testing.assert_array_equal(x, np.zeros_like(v))

    def test_occlusion_moves_foreground_at_three_scales(self):
        outputs = []
        for scale in [0.08, 1.0, 37.0]:
            v, t, n, e = scene(scale=scale)
            x, r = recover(v, t, [e], 30.0 * scale, radius=0.112)
            self.assertTrue(np.isfinite(x).all())
            take = (np.abs(v[:n, 0] / scale) > 13) & (np.abs(v[:n, 1] / scale) < 9)
            # No displacement of the background even underneath the step.
            self.assertGreater(float(np.median(x[:n, 0][take] / scale)), 1.0)
            np.testing.assert_array_equal(x[n:], np.zeros_like(x[n:]))
            outputs.append(x / scale)
        for sample in outputs[1:]:
            np.testing.assert_allclose(sample, outputs[0], rtol=0.005, atol=0.003)

    def test_invisible_reference_cannot_drive_motion(self):
        v, t, n, e = scene()
        dx, log = recover(v, t, [replace(e, valid=np.zeros_like(e.valid))], 30.0)
        np.testing.assert_array_equal(dx, np.zeros_like(dx))
        self.assertFalse(log["views"])

    def test_nearby_disconnected_patch(self):
        v, t = patch(21, 0.0)
        n = len(v)
        vertices = np.float32(np.vstack([v, v + [0.0, 0.0, 0.001]]))
        faces = np.vstack([t, t + n])
        mass = np.zeros((len(vertices), 9), "f")
        mass[n // 2] = records(np.array([[0.0, 1.0, 0.0]]), np.ones(1), np.ones(1))[0]
        u = diffuse(vertices, faces, mass, 3.0)
        self.assertGreater(u[n // 2, 1], 0.2)
        np.testing.assert_array_equal(u[n:], np.zeros_like(u[n:]))
        self.assertEqual(np.abs(u[:n, :][:, [0, 2]]).max(), 0.0)
