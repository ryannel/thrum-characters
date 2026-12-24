"""Previous locks must survive actual camera measurement, even on a bad proposal."""

from pathlib import Path
import sys
import unittest
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.view_lock import damage, Error, proposal, backtrack, update
from harness.retained_rays import projectors, operator, cast
from harness.dental_sequence import View
from inspection.crown_address import screen
from inspection.visibility import Evidence
from inspection.tooth_instances import Reading
from tests.test_crown_surface import fixture, targets


class PriorViews(unittest.TestCase):
    def test_ceiling_has_no_drift_and_missing_is_not_success(self):
        lock = update({}, {"a": Error(0.14, 0.02)})
        again = update(lock, {"a": Error(0.15, 0.02)})
        self.assertEqual(lock, again)
        self.assertIn("a", damage(again, {"a": Error(0.161, 0.02)}))
        self.assertRaises(ValueError, damage, lock, {"b": Error(0.15, 0.02)})
        self.assertRaises(ValueError, Error, np.nan, 0.2)
        self.assertRaises(ValueError, Error, 1.0, -0.01)
        self.assertLess(update(lock, {"a": Error(0.1, 0.02)})["a"], lock["a"])

    def test_trial_rejection(self):
        def cost(x):
            return float((x[0] - 3.0) ** 2)

        prev = np.array([0.0])
        test = np.array([3.0])
        x, log = backtrack(
            prev, test, cost, lambda z: {} if z[0] < 2.0 else {"bad": 1.0}
        )
        self.assertTrue(0.0 < x[0] < 2.0)
        self.assertLess(log["end"], log["start"])
        x, log = backtrack(prev, test, cost, lambda z: {"conflict": 1.0})
        self.assertEqual(log["accepted"], 0.0)
        np.testing.assert_array_equal(x, prev)

    def test_post_observation_null_space(self):
        P = projectors(
            4,
            [
                (
                    np.array([0, 2, 3]),
                    np.array([[0, 0, 1.0], [0, 0, 1.0], [0, 0, 1.0]]),
                ),
                (np.array([0, 3]), np.array([[1.0, 0, 0], [0, 0, -1.0]])),
            ],
        )
        x = (operator(P) @ np.ones(12)).reshape(4, 3)
        np.testing.assert_allclose(x, [[0, 0, 0], [1, 1, 1], [0, 0, 1], [0, 0, 1]])
        self.assertRaises(
            ValueError, projectors, 1, [(np.array([1]), np.zeros((1, 3)))]
        )
        self.assertRaises(
            ValueError, projectors, 1, [(np.array([0]), np.zeros((1, 3)))]
        )
        a = sparse.csr_matrix([[1.0, 0.0]])
        b = sparse.csr_matrix([[1.0, 1.0]])
        y = proposal(
            0.03 * sparse.eye(2),
            np.zeros(2),
            (b, np.ones(1)),
            [(a, np.zeros(1))],
            stiffness=300,
        )
        self.assertLess(y[0], 0.001)
        self.assertGreater(y[1], 0.9)

    def test_known_camera_sequence(self):
        arc, poses = fixture()
        _, observations = targets(arc, poses)
        views = []
        for t in observations:
            s = t.shot
            p = poses[s.action]
            shape = t.opening.shape

            def measured(mask):
                return Evidence(mask, mask, mask, 1.0)

            pieces = {i: Reading(5, m, m, m, 1.0, 1.0, 4) for i, m, w in t.patches}
            g = dict(
                opening=measured(np.ones(shape, bool)),
                enamel=measured(np.zeros(shape, bool)),
                upper_teeth=measured(np.zeros(shape, bool)),
                lower_teeth=measured(np.zeros(shape, bool)),
            )
            v = View(arc, p, (s, g, pieces, dict(chroma="ok")), 0.36, 1.0, 0.0)
            np.testing.assert_array_equal(
                v.render(np.zeros_like(arc.rest)), screen(s, p)
            )
            views.append(v)
        states = {k: p.action for k, p in poses.items()}
        self.assertRaises(ValueError, cast, arc, poses, states, views[:1])
        self.assertRaises(ValueError, cast, arc, poses, states, views + views[:1])
        self.assertRaises(ValueError, cast, arc, poses, states, views, common=0.44)
        self.assertRaises(
            ValueError, cast, arc, poses, states, views, base=np.array([np.nan])
        )
        ds, history = cast(
            arc, poses, states, views, n=2, trim=True, preflight=True, common=0.44
        )
        self.assertEqual(len(history), 3)
        self.assertTrue(np.any(ds))
        for i, v in enumerate(views):
            self.assertLessEqual(
                v.evaluate(ds[-1])[0], v.evaluate(np.zeros_like(ds[-1]))[0] + 1.0e-10
            )
            for k, ceiling in history[i]["ceilings"].items():
                for h in history[i:]:
                    self.assertLessEqual(h["metrics"][k], ceiling + 1.0e-10)
