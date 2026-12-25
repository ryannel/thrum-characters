import sys
import unittest
from pathlib import Path
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.screen_guard import Aperture, solve_fields


class ApertureCheck(unittest.TestCase):
    def test_crossing(self):
        m = np.zeros((80, 100), bool)
        m[15:65, 20:80] = True
        a = Aperture.from_mask(m, 0.16)
        p = np.array([[80.0, 40], [89, 40], [78, 40], [10, 40], [40, 14]])
        q = np.array([[80.0, 40], [78, 40], [78, 40], [22, 40], [40, 21]])
        use, n, step = a.crossing(p, q, 0.12, 1.0)
        np.testing.assert_array_equal(use, [True, True, False, True, True])
        np.testing.assert_allclose(n, [[1, 0], [1, 0], [-1, 0], [0, -1]], atol=0.0002)
        np.testing.assert_allclose(step, [0, 0.36, 0.52, 1.0], atol=0.0002)

    def test_schur(self):
        gen = np.random.default_rng(16)
        X = sparse.csr_matrix(gen.normal(size=(90, 30)))
        y = gen.normal(size=90)
        H = sparse.eye(30)
        a = solve_fields(H, [(X[:75], y[:75])], [(X[75:], y[75:])])
        b = solve_fields(H, [(X, y)])
        np.testing.assert_allclose(a, b, atol=1.0e-10)

    def test_bad(self):
        with self.assertRaises(ValueError):
            Aperture.from_mask(np.zeros((12, 12), bool), 0.16)
        with self.assertRaises(ValueError):
            solve_fields(sparse.eye(3), [(sparse.eye(3), np.ones(2))])
