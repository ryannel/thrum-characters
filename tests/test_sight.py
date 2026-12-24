"""An unseen component cannot establish a match."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.sight import majority, measure


class CameraSupport(unittest.TestCase):
    def setUp(self):
        # Scene triangle 1 is a lip, 3 is a tooth. The isolated buffer
        # assigns those ids 0 and 1, respectively.
        self.args = dict(
            full=np.array([[0, 1, 2, -1], [3, 0, 2, 1]]),
            solo=np.array([[0, 0, 1, -1], [1, -1, 0, 0]]),
            codes=np.array([0, 2, 1, 3]),
            include=np.array([False, True, False, True]),
            names=["palm", "index", "lip", "tooth", "tongue"],
            pitch=0.25,
        )

    def test_isolated_reindex_and_fraction(self):
        v = measure(**self.args)
        np.testing.assert_array_equal(v.field, [[2, 2, 3, -1], [3, -1, 2, 2]])
        self.assertEqual(
            v.rows["lip"],
            dict(
                samples=4,
                available=0.25,
                covered=0.125,
                fraction=0.5,
                blockers={"index": 1, "palm": 1},
            ),
        )
        self.assertEqual(v.rows["tooth"]["blockers"], {"index": 1})
        self.assertNotIn("tongue", v.rows)
        self.assertEqual(v.blocked.sum(), 3)

    def test_internal_occluder_is_retained(self):
        v = measure(**{**self.args, "full": np.array([[3, 3, 1, -1], [1, 1, 3, 3]])})
        self.assertFalse(v.blocked.any())

    def test_empty_component_is_unknown(self):
        self.assertEqual(measure(**{**self.args, "solo": np.full((2, 4), -1)}).rows, {})

    def test_missing_scene_hits_and_bad_indices(self):
        for k, arg in [
            ("pitch", 0),
            ("pitch", float("nan")),
            ("solo", np.full((2, 4), 2)),
            ("include", [0, 1, 0, 1]),
            ("full", np.full((2, 4), -1)),
            ("full", np.full((2, 4), -2)),
        ]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                measure(**{**self.args, k: arg})

    def test_order_and_ties(self):
        t = np.array([[0, 1, 2], [0, 2, 3], [0, 1, 4], [1, 3, 4]])
        for i in range(3):
            np.testing.assert_array_equal(
                majority([3, 5, 3, 2, 5], np.roll(t, i, axis=1)), [3, 3, 5, 5]
            )
        np.testing.assert_array_equal(
            majority([3, 5, 3, 2, 5], [[3, 0, 1], [0, 1, 3], [1, 3, 0]]), [2] * 3
        )
        with self.assertRaises(ValueError):
            majority([1, 2], [[0, 1, -1]])


if __name__ == "__main__":
    unittest.main()
