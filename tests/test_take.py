"""Portable motion tests against known FK, independent of portraits."""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from base import T, human, skeleton, FACS
import json
from take import solve, foot, face, SIDES


class Motion(unittest.TestCase):
    def test_plants_and_lift(self):
        recipe = json.loads((T / "recipe-wardrobe.json").read_text())
        for frame in ["male", "female"]:
            v = human({**recipe, "frame": frame})
            j = {k: x[0] * 0.1 for k, x in skeleton(v)[0].items()}
            length = sum(
                np.linalg.norm(j[a] - j[b])
                for a, b in [("LeftLeg", "LeftFoot"), ("LeftUpLeg", "LeftLeg")]
            )
            for t in np.linspace(0, 7, 85):
                hip, r = solve(j, t)
                for i, s in enumerate(SIDES):
                    a, b, c = [j[s + k] for k in ["UpLeg", "Leg", "Foot"]]
                    thigh = r[s + "UpLeg"]
                    shin = thigh * r[s + "Leg"]
                    end = hip - j["Hips"] + a + thigh.apply(b - a) + shin.apply(c - b)
                    np.testing.assert_allclose(
                        end, c + foot(t, i, 0.49 * length), atol=1.0e-7
                    )
                    self.assertLess((shin * r[s + "Foot"]).magnitude(), 1.0e-8)
                self.assertFalse(set(face(t)) - set(FACS))
                self.assertTrue(all(0 <= x <= 1 for x in face(t).values()))
