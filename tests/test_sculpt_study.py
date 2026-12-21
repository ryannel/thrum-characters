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
    def test_fit_exclusion_preserves_observations_and_validation(self):
        import json
        from sculpt.job import run

        anchors = sphere()[::2]
        def capture(recipe):
            for o in anchors:
                yield o, np.zeros((*o.z.shape, 3), "uint8"), {}
        called = []
        def omit(rgb, name):
            called.append(name)
            rgb[:] = 255
            return np.indices(rgb.shape[:2])[0] > 28
        spec = dict(
            subject="sphere", title="sphere", task="unit", inputs={}, layout=[4, 1],
            pixels=[65, 65], range=1., step=.04, bounds=[.56]*3, rights="test", scale="test",
            decision="test", cameras=[dict(name=o.name) for o in anchors],
            fit=[o.name for o in anchors[:3]], stages=[
                dict(id="seed", label="Seed", settings={}, note=""),
                dict(id="raw", label="Raw", parent="seed", settings={}, note=""),
                dict(id="guard", label="Guard", parent="seed", settings={}, note="", exclude="x")
            ])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            trial = run(spec, path, adapter=capture, exclusions={"x": omit})
            def load(stage):
                return json.loads((path/"review"/(trial["builds"][stage]+".json")).read_bytes())
            raw, guard = load("raw"), load("guard")
            self.assertEqual(raw["frames"], guard["frames"])
            self.assertEqual(raw["calibration"], guard["calibration"])
            self.assertEqual(called, spec["fit"])
            self.assertGreater(min(guard["excludedPixels"].values()), 0)
            self.assertNotEqual(raw["solver"], guard["solver"])
            self.assertFalse(guard["frames"][-1]["used"])
            self.assertEqual(set(guard["stats"]["views"]), {o.name for o in anchors})
            self.assertTrue(all(o.valid.sum() == anchors[0].valid.sum() for o in anchors))

    def test_local_damping_propagates_down_a_strip(self):
        # A long shared edge in the four-view gatehouse exhausted ten local
        # attempts. A short strip reproduces the travelling fold without images.
        n = 30
        xyz = np.array([[x, y, 0] for x in range(n) for y in range(2)], float)
        t = np.array(
            [[i, i + 2, i + 1] for i in range(0, 2 * n - 2, 2)]
            + [[i + 1, i + 2, i + 3] for i in range(0, 2 * n - 2, 2)]
        )
        mesh = Surface(xyz, t, np.zeros(len(xyz)))
        axis = np.tile([1.0, 0, 0], (len(xyz), 1))
        delta = np.full(len(xyz), -3.0)
        delta[:2] = 0
        normals, _ = fit.face_geometry(xyz, t)
        points, motion, checks = fit.guarded_step(mesh, normals, axis, delta)
        self.assertGreater(checks, 10)
        self.assertTrue(np.any(motion))
        self.assertTrue((motion[:2] == 0).all())
        final, _ = fit.face_geometry(points.astype("f"), t)
        self.assertTrue((final[:, 2] > 0).all())

    def test_failed_float32_orientation_is_never_exported(self):
        xyz = np.array([[1e8, 0, 0], [1e8 + 1, 0, 0], [1e8, 1, 0]])
        mesh = Surface(xyz, np.array([[0, 1, 2]]), np.zeros(3))
        with self.assertRaisesRegex(ValueError, "export precision"):
            fit.guarded_step(mesh, np.array([[0, 0, 1]]), mesh.axes(), np.zeros(3))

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
