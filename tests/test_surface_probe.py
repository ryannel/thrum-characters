"""An opening visible to a pixel need not be traversable at mesh resolution."""

from itertools import product
from unittest import TestCase
import numpy as np
from tests.test_solid_clearance import cavity, run_grid
from depth.shell import solid


def aperture(width):
    data = cavity(1)
    data[9:39, 11:31, 15:33] = 0.0
    data[23 : 23 + width, 6:22, 23 : 23 + width] = 0.0
    return data


class TestProbePath(TestCase):
    def test_isolated_centres_behind_a_short_channel(self):
        for width in (3, 4):
            data = aperture(width)
            base, _ = solid.fill_hidden(data, 0.49, 1)
            coarse, _ = solid.at_resolution(data, 0.49, 1, 1.75)
            np.testing.assert_array_equal(base, coarse)
            _, _, without = run_grid(data, genus=None)
            self.assertLess(without["euler"], 2)
            v, t, stats = run_grid(data)
            self.assertTrue(stats["cavityRetry"]["centreConnectivity"])
            self.assertEqual(stats["euler"], 2)
            self.assertTrue(stats["closed"])
            # Physical unit changes do not affect the topological decision.
            p, f, _ = run_grid(data, span=16.0)
            np.testing.assert_array_equal(f, t)
            np.testing.assert_array_equal(p, v * 16.0)

    def test_no_change_to_first_voxel_along_a_direct_ray(self):
        data = aperture(4)
        filled = solid.isolated_clearance(data, 0.49, 2)
        self.assertTrue(filled.any())
        self.assertFalse((filled & (data > 0.49)).any())
        for direction in product((-1, 0, 1), repeat=3):
            if not any(direction):
                continue
            # Query independently from each newly filled cell, backwards.
            coords = np.argwhere(filled)
            for _ in range(max(data.shape)):
                coords = coords - direction
                if not len(coords):
                    break
                self.assertTrue(
                    ((coords >= 0) & (coords < data.shape)).all(), direction
                )
                coords = coords[data[tuple(coords.T)] <= 0.49]
            self.assertEqual(len(coords), 0)

    def test_keep_a_resolvable_passage_and_reject_wrong_topology(self):
        d = aperture(5)
        self.assertFalse(solid.isolated_clearance(d, 0.49, 2).any())
        with self.assertRaisesRegex(ValueError, "Unexpected topology"):
            run_grid(d)

    def test_open_air_and_flat_ground_make_no_cavity(self):
        for f in (False, True):
            d = np.zeros((17, 13, 22))
            if f:
                d[6:, :, :] = 1.0
            self.assertFalse(solid.isolated_clearance(d, 0.49, 1).any())
        with self.assertRaises(ValueError):
            solid.isolated_clearance(d, 0.49, 0)
