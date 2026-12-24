"""An edit can keep upper enamel fixed and still have the wrong motion."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.expression_guard import Face, response


def face(smile, opening, scale=1.0, offset=0):
    p = np.zeros((478, 2))
    p[[33, 263, 133, 362], 0] = [-50, 50, -15, 15]
    p[152, 1] = 110 + 20 * opening
    p[[61, 291], 0] = [-30 - 12 * smile, 30 + 12 * smile]
    p[[159, 386], 1] = -6 + 3 * smile
    p[[145, 374], 1] = 6 - 3 * smile
    p[[50, 205, 187, 280, 425, 411], 1] = 25 - 8 * smile
    p[14, 1] = 30 * opening
    return Face(
        p * scale + offset,
        dict(
            mouthSmileLeft=smile,
            mouthSmileRight=smile,
            eyeSquintLeft=0.6 * smile,
            eyeSquintRight=0.6 * smile,
            jawOpen=opening,
        ),
    )


class Response(unittest.TestCase):
    def setUp(self):
        self.target = (face(0, 0), face(1, 0.2), face(0, 0.8))

    def test_scale_and_positional_offset(self):
        side = (face(0, 0, 1.31, 50), face(1, 0.2, 1.31, 50), face(0, 0.8, 1.31, 50))
        r = response(self.target, side)
        self.assertEqual(r["state"], "screened")
        self.assertFalse(r["carryover"])
        self.assertTrue(all(abs(v) < 1.0e-6 for v in r["bias"].values()))

    def test_open_laugh_is_not_an_open_vowel(self):
        r = response(self.target, (*self.target[:2], face(0.93, 0.8)))
        self.assertEqual(r["state"], "excess")
        self.assertEqual(set(r["carryover"]), {"corners", "lids", "malar"})
        self.assertFalse(r["missed_open"])

    def test_no_jaw_action_and_no_calibration(self):
        self.assertTrue(
            response(self.target, (*self.target[:2], face(0, 0)))["missed_open"]
        )
        r = response(self.target, (face(0, 0), face(0, 0.2), face(0, 0.8)))
        self.assertEqual(r["state"], "weak")
        self.assertFalse(r["carryover"])
        with self.assertRaises(ValueError):
            Face(np.zeros((478, 2)), {})
