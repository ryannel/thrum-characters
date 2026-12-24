"""An analytic profile, an asymmetric pose and a fine triangle contact."""

import sys
import unittest
from pathlib import Path
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness import contour_fit as cf
from harness.stage import Lens
from harness.sliding_contact import separate


class ProfileTargets(unittest.TestCase):
    def setUp(self):
        self.b = np.array(
            [[0.0, 32.0, 15.0], [0.0, 7.0, 6.0], [0.0, -9.0, 5.0], [90.0, 0.0, 0.0]]
        )
        self.reg = {n: np.array([i]) for i, n in enumerate(("nose", "upper", "lower"))}
        self.names = ["rest", "smile"]
        self.data = {}
        self.c = {}
        for name, side in (("left", -1), ("right", 1)):
            R = np.array([[0.0, 0.0, side], [0.0, 1.0, 0.0], [-side, 0.0, 0.0]])
            self.c[name] = Lens(
                [400, 500], R, np.zeros(3), 5.0, np.array([200.0, 250.0]), 0.0
            )
            common = dict(
                nose_dx=0.0, nose_dy=0.0, back=2.0, rise=3.0, neutral=-3.0, lower=-2.0
            )
            ref = dict(main=common, complete=True)
            estimate = dict(
                main=dict(
                    common,
                    nose_dx=-1.0,
                    nose_dy=1.5,
                    back=4.0,
                    rise=1.0,
                    neutral=0.0,
                    lower=-1.0,
                ),
                complete=True,
                rest=dict(nose=[10.0, 10.0], chin=[10.0, 75.0]),
            )
            self.data["smile_" + name] = dict(
                measures=dict(photo=ref, test=estimate), receipt=dict(pitch=0.2)
            )

    def solve(self):
        return cf.targets(
            dict(cases=self.data),
            dict(test=self.c),
            self.reg,
            {a: self.b for a in self.names},
        )

    def test_sagittal_and_relative(self):
        a = self.solve()
        np.testing.assert_allclose(a["rest", "upper"], [0.0, 0.0, -3.0])
        np.testing.assert_allclose(a["smile", "nose"], [0.0, 1.5, 1.0])
        np.testing.assert_allclose(a["smile", "upper"], [0.0, 2.0, 2.0])
        delta = cf.fields(self.b, np.zeros(3), self.reg, a, self.names, back=1.0)
        np.testing.assert_allclose(delta[:, 1], [[0, 0, -3], [0, 2, -1]], atol=1.0e-9)
        np.testing.assert_allclose(delta[:, 2], [[0, 0, -1], [0, 0, -1]], atol=1.0e-9)
        self.assertAlmostEqual(abs(delta[:, 3]).max(), 0.0)

    def test_no_invented_pose(self):
        for r in self.data.values():
            r["measures"]["test"]["complete"] = False
        with self.assertRaises(ValueError):
            self.solve()
        with self.assertRaises(ValueError):
            cf.identify([([0.0, 0.0], 3.0)])
        with self.assertRaises(ValueError):
            cf.identify([([0.02], 2.0)])

    def test_editable_combination(self):
        names = ["rest", "aa", "ee"]
        np.testing.assert_allclose(
            cf.weights(names, {"mouthShrugUpper": 0.5}), [1.0, 0.0, 0.0]
        )
        np.testing.assert_allclose(
            cf.weights(names, {"Detail Aa": 0.4, "Detail Ee": 0.35}), [0.25, 0.4, 0.35]
        )
        with self.assertRaises(ValueError):
            cf.weights(names, {"Detail Aa": 1.0, "Detail Ee": 0.25})

    def test_transfer_separating_planes(self):
        p = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 1.0],
            ]
        )
        t = np.arange(6).reshape(2, 3)
        pair = np.array([[1, 0]])
        # Last triangle is a fixed tooth. Rows of a subdivided triangle
        # interpolate two editable material displacements.
        op = sparse.csr_matrix([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
        actual = cf.cuts(p, t, pair, op)
        target = separate(p, t, pair, np.ones(3, bool))
        np.testing.assert_allclose(actual.floor, target.floor)
        change = np.array([[0.15, 0.42, 1.25], [0.52, 0.25, 0.28]])
        np.testing.assert_allclose(
            actual.rows @ change.ravel(), target.rows @ (op @ change).ravel()
        )
        self.assertTrue(np.any(actual.rows @ change.ravel() < actual.floor))
        with self.assertRaises(ValueError):
            cf.cuts(p, t, pair, sparse.csr_matrix(op.shape))
