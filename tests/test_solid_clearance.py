"""A sampled tunnel must not be fixed by weakening the topology check."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
from tests.test_sculpt_core import cube
from depth.shell import solid


def cavity(width):
    # A closed cavity with thin walls on x and a vent in y. At this
    # resolution Gaussian filtering can breach both thin walls.
    data = np.zeros((48, 48, 48), "f")
    data[8:40, 8:40, 8:40] = 1.
    data[9:39, 17:31, 17:31] = 0.
    data[23:23+width, 6:22, 23:23+width] = 0.
    return data


def run_grid(data, *, span=1., genus=0, sigma=1.75, clearance=1):
    with patch.object(solid, "density", return_value=(data, np.zeros(3))):
        return solid.remesh(*cube(), span, pitch=1., sigma=sigma, clearance=clearance, genus=genus)


class TestScaleOfHiddenSpace(TestCase):
    def test_preexisting_correct_result_is_identical(self):
        data = cavity(1)
        v, t, report = run_grid(data)
        x, f, reference = run_grid(data, genus=None)
        self.assertEqual(report, reference)
        np.testing.assert_array_equal(x, v)
        np.testing.assert_array_equal(f, t)
        self.assertNotIn("cavityRetry", report)

    def test_hidden_void_can_break_through_a_thin_wall(self):
        data = cavity(3)
        original = data.copy()
        _, _, before = run_grid(data, genus=None)
        self.assertEqual(before["euler"], 0)
        x, f, after = run_grid(data)
        self.assertEqual(after["euler"], 2)
        self.assertTrue(after["closed"])
        check = after["cavityRetry"]
        self.assertEqual(check["rejected"]["euler"], 0)
        self.assertGreater(check["addedVoxels"], 0)
        self.assertEqual(check["filterMm"], 1.75)
        self.assertEqual(after["clearanceMm"], 2.)
        np.testing.assert_array_equal(original, data)
        y, t, scaled = run_grid(data, span=8.)
        np.testing.assert_array_equal(x * 8., y)
        np.testing.assert_array_equal(f, t)
        self.assertEqual(scaled["clearanceMm"], 16.)

    def test_exposed_dent_and_previous_fill_survive(self):
        data = cavity(3)
        data[8:13, 9:17, 9:17] = 0.
        first, _ = solid.fill_hidden(data, .49, 1)
        retry, r = solid.at_resolution(data, .49, 1, 1.75)
        self.assertEqual(r, 2)
        self.assertTrue((first <= retry).all())
        np.testing.assert_array_equal(data[:14, :17, :17], retry[:14, :17, :17])
        self.assertEqual(retry[24, 24, 24], 1.)

    def test_real_tunnel_must_not_be_sealed(self):
        data = cavity(7)
        with self.assertRaisesRegex(ValueError, "Unexpected topology"):
            run_grid(data)
        # A requested handle is a valid result. No repair is appropriate.
        _, _, report = run_grid(cavity(3), genus=1)
        self.assertEqual(report["euler"], 0)
        self.assertNotIn("cavityRetry", report)
        with self.assertRaisesRegex(ValueError, "Unexpected topology"):
            run_grid(cavity(3), clearance=0)
