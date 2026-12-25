import unittest
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.control_attribution import attribute, blocks, describe


class Audit(unittest.TestCase):
    def test_orders(self):
        # Shared interaction of 6, independent additive motion of 1 and 2.
        a = np.array([9.0, 10.0, 11.0, 18.0])
        np.testing.assert_array_equal(attribute(a), [4, 5])
        np.testing.assert_array_equal(attribute(np.r_[a, a]), [4, 5, 0])
        np.testing.assert_allclose(attribute(np.r_[np.zeros(7), 6.0]), [2, 2, 2])
        self.assertEqual(
            blocks(
                {"mouth": 0.1, "jaw": 0.3, "eye": 0.0},
                {"lower": "jaw", "lips": "mouth"},
            ),
            [{}, {"jaw": 0.3}, {"mouth": 0.1}, {"jaw": 0.3, "mouth": 0.1}],
        )

    def test_context(self):
        a = np.array([[4, 4], [4, 2], [5, 4], [5, 2]])
        r = describe(a, [[3, 3], [4, 1]], 0.25)
        self.assertEqual(r["excursion_error"], 0)
        self.assertEqual(r["rest_error"], 0.25)
        self.assertEqual(r["pose_error"], 0.25)
        self.assertEqual(r["contributions"], [0.125, -0.25][::-1])

    def test_reject(self):
        for v in ([1], [1, 2, 4], [2, np.nan], [], np.zeros((2, 0))):
            with self.assertRaises(ValueError):
                attribute(v)
        for group in ({"nose": "n"}, {"jaw": "j", "joint": "jaw"}):
            with self.assertRaises(ValueError):
                blocks({"jaw": 1}, group)
        with self.assertRaises(ValueError):
            describe([[1], [2]], [[1], [np.inf]], 1)
