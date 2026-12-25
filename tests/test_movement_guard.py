import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.face_orientation import compare
from inspection.arch_contacts import Attachments
from harness.differential_repair import restore
from harness.travel_interval import Pulse


class MovementGuard(unittest.TestCase):
    def test_return_gradient(self):
        p = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [2.0, 1.0, 0.0],
            ]
        )
        t = np.array([[0, 1, 2], [1, 3, 2], [1, 4, 3]])
        mobile = np.array([True, True, True, True, False])
        v = p.copy()
        v[0] = [0.8, 0.9, 0.03]
        info = compare(p, v, t).summary()
        self.assertEqual(info["negative"], 1)
        self.assertEqual(info["weakest_triangle"], 0)
        q = restore(v, p, t, mobile)
        self.assertGreater(compare(p, v + q, t).normal_cosine.min(), 0.99)
        np.testing.assert_array_equal(q[-1], 0.0)
        np.testing.assert_array_equal(restore(p, p, t, mobile), np.zeros_like(p))
        np.testing.assert_allclose(restore(v + 4, p + 4, t, mobile), q, atol=1.0e-10)
        v[0] = v[1]
        self.assertEqual(compare(p, v, t).area_ratio.min(), 0.0)
        with self.assertRaises(ValueError):
            compare(v, p, t)

    def test_gum_insertions(self):
        t = np.arange(30 * 3).reshape(-1, 3)
        p = np.tile([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.1, 0.1, 0.0]], (30, 1))
        x = np.tile(np.r_[-7:0, 1:8], 2)
        p[:84, 0] += np.repeat(x, 3)
        p[42:84, 1] -= 1
        q = p.copy()
        q[42:84, 1] -= 1.0
        q[-3:, 1] -= 1.0
        r = np.r_[np.full(28, 4), 6, 6]
        u = Attachments.from_open(p, t, r, q)
        pairs = np.array([[0, 28], [0, 29], [14, 29], [14, 28], [7, 20], [28, 29]])
        self.assertEqual(u.keep(pairs).tolist(), [False, True, False, True, True, True])
        self.assertEqual(sum(u.groups(pairs).values()), 4)
        unsigned = Attachments.from_open(p, t.astype(np.uint32), r, q)
        np.testing.assert_array_equal(unsigned.keep(pairs), u.keep(pairs))
        for bad in [t[:0], t - 1, t + 1]:
            with self.assertRaises(ValueError):
                Attachments.from_open(p, bad, r[: len(bad)], q)
        q[-1] = p[-1]
        with self.assertRaises(ValueError):
            Attachments.from_open(p, t, r, q)

    def test_protected_interval(self):
        pulse = Pulse.from_samples([0.15, 0.85], [0.67, 0.75])
        self.assertEqual((pulse.lo, pulse.hi), (0.15, 0.85))
        x = np.array([0.0, 0.15, 0.64, 0.85, 1.0])
        y = pulse.weight(x)
        self.assertEqual(np.count_nonzero(y), 1)
        self.assertTrue(0.0 < y[2] < 1.0)
        self.assertAlmostEqual(
            pulse.weight(0.15 + 0.7 * pulse.power / (1 + pulse.power)), 1.0
        )
        for protected, hit in [
            ([0.2], [0.0]),
            ([0.65], [0.5, 0.9]),
            ([0.1], [0.1, 0.7]),
            ([], [1.0]),
        ]:
            with self.assertRaises(ValueError):
                Pulse.from_samples(protected, hit)
