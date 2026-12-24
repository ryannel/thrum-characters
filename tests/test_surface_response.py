"""Known response and guard rails, independent of stored portraits and Blender."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from base import unit
from harness.stage import Lens
from harness.surface_response import gradient, bounded, basis, observe, solve, slopes
from inspection.plane import Plane
from inspection.measure import Reading
from inspection.projection import draw


def grid():
    y, x = np.indices((17, 17))
    i = (y * 17 + x)[:-1, :-1].ravel()
    tri = np.vstack([np.c_[i, i + 1, i + 18], np.c_[i, i + 18, i + 17]])
    rest = np.c_[x.ravel() - 8, y.ravel() - 8, np.zeros(x.size)] * 3.0
    r = np.linalg.norm(rest, axis=1)
    free = np.clip((20.0 - r) / 5.0, 0, 1)
    return rest, tri, free


def lens(yaw):
    R = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
    return Lens(np.full(2, 120), R, np.zeros(3), 2.0, np.array([59.5, 59.5]), 0.001)


class Response(unittest.TestCase):
    def test_ray_derivative(self):
        cam = lens(35)
        n = unit(np.array([[0.37, 0.11, 1.0]]))
        uv = np.array([[45.2, 75.2]])
        z = np.array([19.0])
        g, axis, denom = slopes(cam, uv, z, n)
        a = cam.back(np.c_[uv, z])

        def depth(p, x):
            start = cam.back(np.c_[p, [0.0]])
            b = cam.back(np.c_[p, [1.0]])
            nn = n @ cam.R
            return np.sum(nn * (x - start)) / np.sum(nn * (b - start))

        eps = 0.0001
        for i, v in enumerate(np.eye(2)):
            self.assertAlmostEqual(
                (depth(uv + eps * v, a) - z[0]) / eps, g[0, i], places=5
            )
        for i, v in enumerate(np.eye(3)):
            self.assertAlmostEqual(
                (depth(uv, a + eps * v) - z[0]) / eps, axis[0, i], places=5
            )

    def test_clamp_shear_and_keep_pins(self):
        v, t, w = grid()
        D = gradient(v, t)
        np.testing.assert_allclose(np.linalg.norm(D @ v, axis=1), 1.0)
        desired = v * np.array([0.0, -1.6, 0.3])
        desired[:, 2] += 4.0
        shift, diag = bounded(v, t, desired, w, limit=0.3, cap=3.0)
        np.testing.assert_array_equal(shift[w == 0], 0.0)
        self.assertLessEqual(np.linalg.norm(shift, axis=1).max(), 3.000001)
        self.assertGreater(diag["affected"], 0)
        self.assertLessEqual(
            np.linalg.norm((D @ shift).reshape(-1, 6), axis=1).max(), 0.300001
        )
        with self.assertRaises(ValueError):
            gradient(v, np.array([[0, 1, 2]]))
        with self.assertRaises(ValueError):
            basis(v, np.zeros(len(v)))

    def test_synthetic_camera_roundtrip_and_pinned_boundary(self):
        v, t, w = grid()
        W, _ = basis(v, w, radius=5.0)
        np.testing.assert_allclose(np.asarray(W.sum(1)).ravel(), w)
        end = v.copy()
        end[:, 2] = 3.0 * w * np.exp(-np.sum(v * v, axis=1) / 132.0)
        terms = []
        pl = Plane(np.array([59.5, 59.5]), 0.5, (120, 120), 0.5)
        yc, xc = np.indices(pl.size)
        anchor = np.hypot(yc - 60, xc - 60) > 37.0
        for yaw in [0, -26, 26]:
            cam = lens(yaw)

            def read(p):
                im = draw(cam, pl, p, t, np.ones(len(t), dtype="u1"))
                return Reading(im.normal, im.depth, im.hit >= 0, 0.5)

            data = [read(v), read(end)]
            pair = SimpleNamespace(
                camera=cam,
                plane=pl,
                bearing=str(yaw),
                row={"residual_px": [0.15], "pitch": 0.5},
                regions=SimpleNamespace(anchor=anchor),
                reference=[data, data],
            )
            terms.extend(observe(pair, t, v, v, W, tracks=False))
        d, info = solve(W, t, v, terms)
        self.assertGreater(info["count"], 1000)
        self.assertGreater(d[len(v) // 2, 2], 2.0)
        self.assertLess(np.linalg.norm(v + d - end), np.linalg.norm(v - end) * 0.4)
        np.testing.assert_array_equal(d[w == 0], 0.0)
        with self.assertRaises(ValueError):
            solve(W, t, v, terms, depth_gain=-1.0)


class QuietEvidence(unittest.TestCase):
    def test_return_to_quiet_is_distinct_from_lost_tracks(self):
        from inspection.flow import Tracks, track_report
        from inspection.regions import Regions
        from inspection.records import Record, compare

        tr = Tracks(
            np.c_[np.arange(12), np.ones(12)],
            np.zeros((12, 2)),
            np.ones(12),
            np.zeros(12),
            np.ones(12),
            np.zeros(12),
        )
        reg = Regions(np.ones((4, 16), dtype=int), ("temple",), None)

        def run(x, count):
            info = track_report(
                reg, tr, np.full((12, 2), x), np.arange(12) < count, 0.1
            )["temple"]
            book = Record("actor", "layer", "sha", "dev", "face", "rules")
            case = book.case("smile", "oblique", {})
            book.add(
                case,
                "temple",
                "movement",
                info["status"],
                "mm",
                error=info.get("median_error"),
                tolerance=0.8,
                coverage=count / 12,
            )
            return book.result(), info["status"]

        start, state = run(2.0, 12)
        quiet, finish = run(0.1, 12)
        missing, end = run(0.1, 3)
        self.assertEqual((state, finish, end), ("excess", "quiet", "insufficient"))
        key = "smile/oblique/temple/movement"
        self.assertEqual(compare(start, quiet)["rows"][key]["change"], "improved")
        self.assertEqual(compare(start, missing)["rows"][key]["change"], "lost")
