import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.lip_roll import roll, Release


def bands():
    # Two sides of an arc sampled more densely on the upper lip.
    b = np.arange(280).reshape(2, 7, 20)
    b[1, :, [0, -1]] = b[0, :, [0, -1]]
    v = np.zeros((311, 3))
    v[280:] = 100.0
    x = np.r_[np.linspace(0, 20, 13), np.linspace(20, 0, 8)[1:]]
    for s, indices in enumerate(b):
        for j, r in enumerate(indices):
            v[r, 0] = (-1) ** s * x
            v[r, 1] = np.r_[np.ones(13), -np.ones(7)] * (0.04 + abs(j - 2) * 0.82)
            v[r, 2] = (
                -x * x * 0.01 + (j - 2) + np.where(np.arange(20) <= 12, 0.43, -0.43)
            )
    return v, b


class Margin(unittest.TestCase):
    def test_support(self):
        p, b = bands()
        q = roll(p, b)
        self.assertTrue(np.all(q[:, 0] == 0.0))
        self.assertTrue(np.all(q[280:] == 0.0))
        self.assertLess(q[b[0, 2, 0], 1], 0.0)
        self.assertGreater(q[b[1, 2, -1], 1], 0.0)
        np.testing.assert_allclose(roll(p, b[::-1]), q, atol=1.0e-8)
        np.testing.assert_allclose(roll(p + [14, 1000, 123], b), q, atol=1.0e-9)
        np.testing.assert_allclose(
            roll(p, b, angle=0.0, compression=1.0), 0.0, atol=1.0e-12
        )

    def test_invalid(self):
        p, b = bands()
        for a, k in [(p[:60], b), (p, b[:, :, :13]), (p * 0.01, b), (p * np.nan, b)]:
            with self.assertRaises(ValueError):
                roll(a, k)

    def test_open_and_closed(self):
        actions = dict(
            aa=dict(sealed=False, controls={"Detail Aa": 1.0, "jawOpen": 0.85}),
            seal=dict(sealed=True, controls={"mouthRollUpper": 0.3}),
            blink=dict(sealed=True, controls={"eyeBlinkLeft": 1.0}),
        )
        z = Release.from_actions(
            ["mouthRollUpper", "mouthRight", "jawOpen", "eyeBlinkLeft", "Detail Aa"],
            actions,
            2.0,
        )
        for k, r in actions.items():
            self.assertEqual(z.weights(r["controls"]), (float(r["sealed"]), 0.0))
        self.assertEqual(z.weights({"eyeBlinkLeft": 0.91}), (1.0, 0.0))
        for state in [
            {"mouthRight": 0.25},
            {"jawOpen": 0.25},
            {"mouthRollUpper": 0.55},
            {"Detail Aa": 0.25},
        ]:
            np.testing.assert_allclose(z.weights(state), (0.5, 1.0))
        expression, mapping = z.driver()
        self.assertLess(len(expression), 255)
        self.assertEqual(
            set(mapping.values()),
            {"mouthRollUpper", "mouthRight", "jawOpen", "Detail Aa"},
        )
        with self.assertRaises(ValueError):
            z.weights({"jawOpen": float("inf")})
        with self.assertRaises(ValueError):
            Release.from_actions(["mouthRollUpper"], actions)
        actions["blink"]["controls"]["Detail Aa"] = 0.1
        with self.assertRaises(ValueError):
            Release.from_actions(["mouthRollUpper", "Detail Aa"], actions)

    def test_release_eases_in_and_out(self):
        r = Release(
            {"jawForward": 0.0, "mouthRollLower": 0.06}, ("Detail Smile",), 2.8, True
        )
        self.assertTrue(r.driver()[0].startswith("smoothstep(0,1,"))
        for k, offset in (
            ("jawForward", 0.0),
            ("mouthRollLower", 0.06),
            ("Detail Smile", 0.0),
        ):
            np.testing.assert_allclose(
                r.weights({k: offset + 0.25 / 2.8}), [0.84375, 0.52734375]
            )
            for endpoint in [offset, offset + 1.0 / 2.8]:
                a, b = [
                    np.array(r.weights({k: endpoint + t}))
                    for t in [-0.000001, 0.000001]
                ]
                self.assertLess(np.linalg.norm(b - a) / 0.000002, 0.0001)
        with self.assertRaises(ValueError):
            Release({"jawForward": 0.0}, ("Detail Smile",), 2.8, "true")

    def test_tail_exponent(self):
        r = Release({"jawForward": 0.0}, ("Detail Smile",), 2.2, exponent=1.5)
        self.assertTrue(r.driver()[0].startswith("pow("))
        p = np.linspace(0.0, 1.0, 51)
        w = np.array([r.weights({"Detail Smile": t}) for t in p])
        self.assertTrue((np.diff(w[:, 0]) <= 0).all())
        self.assertTrue((w >= 0.0).all() and (w <= 1.0).all())
        self.assertLess(r.weights({"Detail Smile": 1.0 / 2.2 - 1e-8})[0], 1e-11)
        self.assertEqual(r.weights({"Detail Smile": 1.0 / 2.2})[0], 0.0)
        with self.assertRaises(ValueError):
            Release(
                {"jawForward": 0.0}, ("Detail Smile",), 2.2, smooth=True, exponent=1.5
            )
