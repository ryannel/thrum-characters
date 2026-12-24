"""Small independent checks on material-coordinate edits and portable weights."""

import subprocess
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.contact import budget_skin
from harness.relieffit import bounded_relief, curvature_gain
from harness.elastic import all_halves, jacobian, stretches
from harness.rebase import match, projection, safe_step


def sheet(n=6):
    y, x = np.mgrid[:n, :n]
    v = np.stack([x, y, x * 0.0], -1).reshape(-1, 3)
    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    return v, a[:, None] + [0, 1, n + 1, n]


class Skin(unittest.TestCase):
    def test_plan_from_cli_without_acquisition(self):
        plan = Path(__file__).resolve().parents[1] / "proof/100-cast/build100.py"
        run = subprocess.run(
            [
                sys.executable,
                str(plan),
                "base",
                "trunk",
                "feet",
                "proposals",
                "skin",
                "articulation",
                "exercise",
            ],
            capture_output=True,
            check=True,
            text=True,
        )
        self.assertIn("proof/98-sculpt/tiles.py normal", run.stdout)
        self.assertIn("proof/100-cast/combinations100.py", run.stdout)
        self.assertNotIn("--run", run.stdout)
        self.assertNotIn("lease.py", run.stdout)

    def test_entering_support(self):
        x = np.tile([0.47, 0.31, 0.16, 0.03, 0.03], (2, 1))
        x[0, 3] += 1e-8
        x[1, 4] += 1e-8
        self.assertGreater(np.max(abs(np.diff(budget_skin(x), axis=0))), 0.02)
        for option in ("taper", "falloff", "compact"):
            z = budget_skin(x, reduction=option)
            np.testing.assert_allclose(z[0], z[1], atol=2e-8)
            self.assertTrue(np.all(np.count_nonzero(z, axis=1) <= 4))
            np.testing.assert_allclose(z.sum(1), 1)
            np.testing.assert_array_equal(
                budget_skin(np.ones((1, 6)), 3, option) > 0, [[1, 1, 1, 0, 0, 0]]
            )
        self.assertGreater(x[1, 4], x[0, 4])

    def test_support(self):
        for x in ([[0.0, 0]], [[1.0, np.nan]]):
            with self.assertRaises(ValueError):
                budget_skin(np.array(x))
        with self.assertRaises(ValueError):
            budget_skin(np.ones((1, 3)), 3, "other")
        x = np.array([[0.25, 0.25, 0.49, 0.01, 0.0]])
        np.testing.assert_allclose(budget_skin(x, 0, "falloff"), x)

    def test_safe_displacement(self):
        v, q = sheet()
        dx = v * 0
        dx[14, 2] = 3
        d, r = bounded_relief(v, q, dx, budget=0.18, check=lambda p, t: [])
        self.assertLessEqual(r["history"][-1]["slope"], 0.18)
        self.assertGreater(np.linalg.norm(d), 0)
        J, _ = jacobian(v, all_halves(q))
        for t in (0.0, 0.2, 0.7, 1.0):
            a, b, *_ = stretches(J @ (v + t * d))
            self.assertGreaterEqual(a.min(), 0.82 - 1e-12)
            self.assertLessEqual(b.max(), 1.18 + 1e-12)
        with self.assertRaises(ValueError):
            bounded_relief(v, q, dx, budget=1)

    def test_contact_and_curvature(self):
        v, q = sheet()
        dx = np.ones_like(v) * 0.03

        def close(p, t):
            return np.array([[0, 20]]) if p[0, 2] > 0.01 else np.zeros((0, 2), int)

        d, r = bounded_relief(v, q, dx, check=close)
        self.assertLessEqual(d[0, 2], 0.01)
        np.testing.assert_allclose(curvature_gain(v, q, dx, 0.1), 1.0)
        w = v.copy()
        w[:, 2] = 2 * np.abs(w[:, 0] - 2)
        self.assertLess(curvature_gain(w, q, dx * 20, 0.15)[2], 0.7)

    def test_projection_and_full_path(self):
        v, q = sheet()
        A, _ = projection(q, len(v), 1)
        active = v[:, 0] > 1
        target = A @ (v + active[:, None] * [0, 0, 0.1])
        d, B, raw = match(v, q, target, active, steps=1)
        self.assertLess(np.linalg.norm(raw - B @ d), 0.2 * np.linalg.norm(raw))
        np.testing.assert_array_equal(d[~active], 0)
        # Reversing both axes has good area at either endpoint only.
        t, m = safe_step(v, q, -2 * v, minimum=0.5)
        self.assertLess(t, 0.15)
        self.assertAlmostEqual(m, 0.5, places=5)
        with self.assertRaises(ValueError):
            match(v, q, target[:-1], active, steps=1)
