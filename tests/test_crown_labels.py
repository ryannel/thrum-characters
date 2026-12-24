"""Source-only segmentation and conservative slot assignment."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.crown_sampler import points
from inspection.tooth_instances import choices, consensus, Reading, Patch
from inspection.crown_address import name, anchored, identify, corroborate


def reading(mask, arch=5):
    return Reading(arch, mask.copy(), mask.copy(), mask.copy(), 0.98, 0.97, 5)


def patch(x, size=256):
    y, z = np.indices((size, size))
    return (abs(z - x) <= 10) & (abs(y - 107) <= 17)


class Segments(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((256, 256, 3), [180, 160, 130], dtype=np.uint8)
        m = np.zeros((2, 3, 256, 256), "B")
        m[:, 0] = patch(67) | patch(195)
        self.capture = dict(
            points=np.array([[68.0, 108.0], [68.0, 109.0]]),
            scores=np.ones((2, 3)),
            stability=np.ones((2, 3)),
            masks=np.packbits(m, axis=-1),
        )

    def test_fragment_belongs_to_seed(self):
        p = choices(self.capture, self.rgb, 0.16)
        self.assertEqual(len(p), 1)
        self.assertEqual(p[0].repeats, 2)
        np.testing.assert_array_equal(p[0].mask, patch(67))
        mirror = choices(self.capture, self.rgb, 0.16, True)
        np.testing.assert_array_equal(mirror[0].mask, patch(67)[:, ::-1])
        self.assertFalse(consensus(p, mirror, (256, 256)))

    def test_consensus_under_perturbation(self):
        a, b = [Patch(patch(x), 5, 0.96, 2) for x in (100, 103)]
        z = consensus([a], [b], (256, 256))[0]
        self.assertLess(z.agreement, 1.0)
        self.assertFalse(np.any(z.core & ~z.likely))
        self.assertFalse(np.any(z.likely & ~z.possible))
        self.assertGreater(z.possible.sum(), z.core.sum())
        self.assertFalse(consensus([a], [Patch(a.mask, 6, 0.96, 1)], (256, 256)))

    def test_malformed_cache(self):
        for key, bad in [
            ("points", np.ones((2, 3))),
            ("points", np.full((2, 2), -1.0)),
            ("scores", np.ones((2, 1))),
            ("stability", np.full((2, 3), np.nan)),
        ]:
            self.assertRaises(
                ValueError, choices, {**self.capture, key: bad}, self.rgb, 0.16
            )
        self.assertRaises(ValueError, points, self.rgb, 0.16, np.zeros((3, 4), bool))
        m = patch(64)
        xy = np.rint(points(self.rgb, 0.16, m)).astype(int)
        self.assertGreater(len(xy), 0)
        self.assertTrue(np.all(m[xy[:, 1], xy[:, 0]]))
        self.assertEqual(points(self.rgb, 0.16, ~np.ones_like(m)).shape, (0, 2))


class Slots(unittest.TestCase):
    def setUp(self):
        self.centers = [33, 62, 89, 116, 140, 167, 194, 223]
        self.items = [reading(patch(c)) for c in self.centers]
        self.first = sum(
            (
                k * r.likely.astype(int)
                for k, r in zip([-4, -3, -2, -1, 1, 2, 3, 4], self.items)
            )
        )

    def test_centred_crop_order_is_independent_of_label(self):
        self.assertEqual(
            anchored(self.items[::-1]), {-3: 6, -2: 5, -1: 4, 1: 3, 2: 2, 3: 1}
        )
        self.assertRaises(ValueError, anchored, self.items[2:])
        self.assertRaises(ValueError, name, 20)
        self.assertEqual(name(19), "LR1")
        self.assertEqual(name(-1), "UR1")

    def test_no_far_arch_or_repeated_view(self):
        front = identify(self.items, self.first, self.first, 0.16)
        profile = identify(self.items, self.first, self.first, 0.16, 1)
        self.assertEqual([x["number"] for x in profile if not x["disputed"]], [-4])
        frames = [
            dict(bearing="front", assignments=front),
            dict(bearing="right", assignments=profile),
        ]
        corroborate(frames)
        self.assertEqual([x["number"] for x in front if not x["disputed"]], [-4])
        other = identify(self.items, self.first, self.first, 0.16)
        corroborate([dict(bearing="front", assignments=other)] * 2)
        self.assertFalse(any(not x["disputed"] for x in other))

    def test_wrong_jaw_cannot_fill_slot(self):
        self.assertEqual(
            identify([reading(patch(140), 6)], self.first, self.first, 0.16), []
        )
        self.assertEqual(identify([], self.first, self.first, 0.16), [])
