"""An unseen camera can be read only in an explicitly separate assessment."""

import sys
import unittest
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(root / p)
    for p in ("proof/100-cast", "proof/83-body", "proof/98-sculpt", "pipeline")
]

from face_angles import bearings, fingerprint
from rotation_set import name, layout, STATES, anchor


class Split(unittest.TestCase):
    def test_complete(self):
        for action in STATES:
            fit = set(bearings(action, None, False))
            check = set(bearings(action, None, True))
            self.assertEqual(len(check), 1)
            self.assertFalse(fit & check)
            self.assertIn("front", fit)
            self.assertEqual(fit | check, set(layout(action)))
            self.assertEqual(list(bearings(action, check, False)), [])
            self.assertEqual(
                len([name(action, k) for k in fit | check]),
                len(set(name(action, k) for k in fit | check)),
            )
            self.assertEqual(name(action, "front"), anchor(action))

    def test_existing(self):
        for action in ["smile", "sad", "aa", "oo"]:
            (held,) = bearings(action, None, True)
            self.assertEqual(name(action, held), "test" + action)
        with self.assertRaises(ValueError):
            list(bearings("blink", ["left45", "invalid"], False))

    def test_fingerprint(self):
        src = dict(records={"front": {"pitch": 0.1}}, basis="v", src="a", seconds=3)
        f = fingerprint(src)
        self.assertEqual(fingerprint(dict(src, seconds=4)), f)
        self.assertNotEqual(fingerprint(dict(src, basis="w")), f)
        src["records"]["front"]["pitch"] += 1e-6
        self.assertNotEqual(fingerprint(src), f)
