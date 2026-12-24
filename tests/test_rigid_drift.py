"""Audit a held feature with known rigid camera motion after image alignment."""

import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.stage import Lens, apply
from inspection.frame_evidence import estimate
from inspection.rigid_drift import Head, assess


class RigidDrift(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(59)
        v = rng.uniform([-74, 40, -23], [74, 115, 43], (128, 3))
        q = np.array([[-4.0, -52.0, 34.0], [4.0, -52.0, 34.0]])
        lens = Lens(
            np.array([2048, 2560]),
            Rotation.from_euler("x", -0.24).as_matrix(),
            np.array([2.0, -3.0, 0.0]),
            5.72,
            np.array([1020.0, 890.0]),
            1.0 / 1050.0,
        )
        aff = np.array([[0.982, 0.023, 24.0], [-0.023, 0.982, -11.0]])
        turn = Rotation.from_euler("zyx", [0.003, 0.034, -0.047])

        def project(p):
            changed = turn.apply(p) + np.array([1.0, -2.0, 11.0])
            return apply(aff, lens.project(changed)[:, :2])

        ref = apply(aff, lens.project(v)[:, :2])
        xy = project(v)
        held = np.arange(len(v)) % 4 == 0
        post = estimate(ref[~held], xy[~held])
        self.dy = float(
            np.mean(
                (apply(post, project(q)) - apply(aff, lens.project(q)[:, :2]))[:, 1]
            )
        )
        self.kw = dict(
            lens=lens,
            affine=aff,
            source=v,
            target=apply(post, xy),
            query=q,
            train=~held,
            test=held,
            dy=self.dy,
            post=post,
        )

    def evaluate(self, **changes):
        h = Head(**dict(self.kw, **changes))
        return dict(train=96, test=32, drift=h.dy, free=h.solve(), fixed=h.solve(True))

    def test_turn_is_not_conflict(self):
        self.assertGreater(abs(self.dy), 2.0)
        for zoom in (False, True):
            r = self.evaluate(zoom=zoom)
            self.assertAlmostEqual(r["free"]["px"], self.dy, places=5)
            self.assertLess(r["fixed"]["held"], 0.001)
            self.assertEqual(assess([r])["status"], "compatible")

    def test_force_perturbed_edge(self):
        vals = [self.evaluate(dy=self.dy - 26.0, zoom=x) for x in (False, True)]
        for r in vals:
            self.assertAlmostEqual(r["fixed"]["px"], self.dy - 26.0, places=6)
            self.assertAlmostEqual(r["free"]["px"], self.dy, places=6)
        self.assertEqual(assess(vals)["status"], "conflict")
        with self.assertRaises(ValueError):
            assess([self.evaluate(), vals[0]])

    def test_no_test_leakage(self):
        y = self.kw["target"].copy()
        y[self.kw["test"]] += 80
        r = self.evaluate(target=y)
        self.assertAlmostEqual(r["free"]["px"], self.dy, places=5)
        self.assertEqual(assess([r])["status"], "weak")
        with self.assertRaises(ValueError):
            self.evaluate(test=self.kw["train"])

    def test_depth_and_support(self):
        v = self.kw["source"].copy()
        v[:, 2] = 0
        with self.assertRaises(ValueError):
            self.evaluate(source=v)
        with self.assertRaises(ValueError):
            self.evaluate(test=np.zeros(len(v), bool))
        with self.assertRaises(ValueError):
            self.evaluate(post=np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            self.evaluate(dy=np.nan)
        with self.assertRaises(ValueError):
            assess([])
