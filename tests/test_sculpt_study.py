"""Small, public geometry checks. No subject cache or provider."""

from pathlib import Path
import tempfile
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from sculpt import fit, hull, checks  # noqa: E402
from sculpt.evidence import orbit, Camera, View  # noqa: E402
from sculpt.surface import Surface  # noqa: E402
from sculpt.store import Cache  # noqa: E402


def sphere():
    y, x = np.mgrid[-32:33, -32:33] / 64
    z = np.sqrt(np.maximum(0.4**2 - x * x - y * y, 0))
    n = np.stack([x, -y, z], axis=-1) / 0.4
    return [
        View(
            str(i), Camera(orbit(i, 0), 64, [32, 32, 0]), z, z > 0, n, foreground=z > 0
        )
        for i in [0, 45, 90, 135, 180, 225, 270, 315]
    ]


class StudyTest(unittest.TestCase):
    def test_roundtrip(self):
        obs = sphere()
        step = 0.035
        axes, field = hull.sample_grid(obs, [0.55] * 3, step)
        mesh, _ = hull.extract(axes, field, step)
        self.assertTrue((np.sum(mesh.xyz * mesh.axes(), axis=1) > 0).all())
        fitted, _ = fit.refine(mesh, obs, step, iterations=2)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "mesh.glb"
            fitted.export(path, fit.support(fitted, obs, step))
            out, counts = Surface.reload(path)
            np.testing.assert_array_equal(out.faces, fitted.faces)
            np.testing.assert_array_equal(out.xyz, fitted.xyz.astype("f"))
            self.assertGreater(counts.mean(), 1)
            for row in checks.measure(out, obs, step).values():
                self.assertGreater(row["iou"], 0.92)
                self.assertGreater(row["angle"]["within"], 0.9)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                Surface.reload(path)

    def test_first_hit_misses_count(self):
        o = sphere()[0]
        tri = Surface(
            np.array([[-0.1, -0.1, 0.4], [0.1, -0.1, 0.4], [0, 0.1, 0.4]]),
            np.array([[0, 1, 2]]),
            np.zeros(3),
        )
        row = checks.measure(tri, [o], 0.05)[o.name]
        self.assertGreater(row["depth"]["missing"], 1000)
        self.assertLess(row["depth"]["within"], 0.1)
        self.assertEqual(row["angle"]["missing"], row["missed"])

    def test_interruption_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            c = Cache(Path(d), False)

            def fail(path):
                (path / "data").write_bytes(b"partial")
                raise RuntimeError

            def good(path):
                (path / "data").write_bytes(b"finished")
                return dict(x=1)

            with self.assertRaises(RuntimeError):
                c.stage("first", {}, fail)
            folder, _ = c.stage("first", {}, good)
            c.stage("first", {}, fail)
            self.assertEqual(c.trace[-1]["state"], "reuse")
            (folder / "data").write_bytes(b"changed")
            c.stage("first", {}, good)
            self.assertEqual(c.trace[-1]["state"], "stale")
            self.assertEqual((folder / "data").read_bytes(), b"finished")
