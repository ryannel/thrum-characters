"""Known arch trajectories with deliberately occluding lips. No inference."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.articulation_guess import responses, JawSamples, clean_seed
from inspection.visibility import Evidence
from tests.test_crown_surface import fixture, camera


class Guess(unittest.TestCase):
    def test_driver_in_combined_rig(self):
        def evaluate(s):
            j = s.get("jawOpen", 0.0)
            return np.array(
                [
                    [
                        2.0 + j,
                        10 + j * (-15 + s.get("mouthClose", 0) * 12),
                        0.68 * s.get("tongueOut", 0) + s.get("mouthOpen", 0),
                    ]
                ]
            )

        v, F = responses(
            evaluate, ["mouthOpen", "jawOpen", "mouthClose", "tongueOut"], 1
        )
        np.testing.assert_allclose(v, [[2, 10, 0]])
        np.testing.assert_allclose(
            F[:, 0], [[0, 0, 1], [1, -15, 0], [0, 12, 0], [0, 0, 0.68]]
        )
        self.assertRaises(ValueError, responses, evaluate, ["mouthClose"], 1)
        self.assertRaises(ValueError, responses, evaluate, ["one", "one"], 1)
        self.assertRaises(ValueError, responses, evaluate, ["jawOpen"], 2)

    def test_relaxation_does_not_change_driven_jaw(self):
        def issue(s):
            return {"fold": 5} if s["mouthSmile"] > 0.61 else {}

        state = dict(jawOpen=0.57, eyeBlink=0.33, mouthSmile=1.0)
        s, p, history = clean_seed(state, lambda c: c, issue)
        self.assertEqual(p, s)
        self.assertEqual(s["jawOpen"], 0.57)
        self.assertEqual(s["eyeBlink"], 0.33)
        self.assertAlmostEqual(s["mouthSmile"], 0.6)
        self.assertEqual(len(history), 5)
        self.assertTrue(history[0]["contacts"])
        self.assertFalse(history[-1]["contacts"])
        self.assertRaises(
            ValueError, clean_seed, state, lambda c: c, lambda v: {"clash": 1}
        )

    def test_bearings_and_opening(self):
        _, poses = fixture()
        p = poses["wide"]

        # The evaluator is arbitrary, so the control is deliberately nonlinear.
        def evaluate(s):
            return p.neutral + (p.action - p.neutral) * s["jawOpen"] ** 2

        samples = JawSamples.measured(evaluate, p.tri, p.part, count=11)
        images = []
        for t in (0, -28, 40):
            shot = camera("pose", t)
            inside = np.zeros(shot.plane.size[::-1], bool)
            inside[60:220, 116:432] = True
            crown = samples.exposed(shot, 7) & inside
            images.append(
                (
                    shot,
                    dict(
                        opening=Evidence(inside, inside, inside, 1.0),
                        lower_teeth=Evidence(crown, crown, crown, 0.92),
                    ),
                )
            )
        r = samples.estimate(images, 0.13)
        self.assertEqual(r["used"], 3)
        self.assertAlmostEqual(r["jaw"], 0.7)
        self.assertAlmostEqual(r["overlap"], 1.0)
        self.assertRaises(ValueError, samples.estimate, images + images[:1], 0.13)
        images[-1][0].split = "reserved"
        self.assertRaises(ValueError, samples.estimate, images, 0.13)
        images[0][1]["lower_teeth"].split_dice = 0.2
        self.assertEqual(samples.estimate(images[:1], 0.13)["jaw"], 0.13)
        self.assertRaises(ValueError, samples.estimate, [], 2.0)

    def test_geometry_validation(self):
        u = np.zeros((4, 10, 3))
        t = np.array([[0, 1, 2], [5, 4, 3]])
        v = np.array([True, False])
        steps = np.linspace(0, 1, 4)
        self.assertRaises(ValueError, JawSamples, steps[::-1], u, t, v)
        self.assertRaises(ValueError, JawSamples, steps, u, t + 10, v)
        self.assertRaises(ValueError, JawSamples, steps, u, t, v | True)
        u[0, 0, 0] = np.inf
        self.assertRaises(ValueError, JawSamples, steps, u, t, v)
