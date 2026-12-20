"""An indented opening may cast a folded disk even with a clean exterior."""

import unittest
import numpy as np
from tests.test_surface_finish import barrel
from condition_edges import rounded
from depth.shell.turns import bends
from depth.shell.safety import storage_clearance
from depth.shell.base_disk import detach
from swept import contacts
from finish import close


def indented(depth):
    body, faces = barrel(160, 48)
    x, y, z = body.T
    z -= depth * np.exp(-0.5 * ((x / 0.054) ** 2 + ((y + 0.75) / 0.22) ** 2)) * (z > 0)
    return body, faces


class TestContraction(unittest.TestCase):
    def test_exact_legacy_output_when_no_retry_is_needed(self):
        v, t = barrel()
        a, b, disk = rounded(v, t, 1.0)
        x, f, log = close(v, t, 1.0, dict(closure={}), [])
        self.assertEqual(disk, log[-1]["disk"])
        np.testing.assert_array_equal(x, a)
        np.testing.assert_array_equal(f, b)

    def test_concavity_in_a_barrel_can_turn_the_closure_inside_out(self):
        for depth, scale in ((0.18, 1.0), (0.26, 80.0), (0.22, 0.07)):
            v, t = indented(depth)
            v *= scale
            self.assertTrue((bends(v, t) > 0).all())
            p, q, _ = rounded(v, t, scale)
            self.assertTrue(
                contacts([p], q, [[0, 0]], margin=storage_clearance(p))[0].any()
            )
            self.assertTrue((bends(p, q) < 0).any())
            x, f, log = close(v, t, scale, dict(closure={}), [])
            disk = log[-1]["disk"]
            self.assertTrue((bends(x, f) > 0).all())
            self.assertFalse(
                contacts([x.astype("f").astype(float)], f, [[0, 0]])[0].any()
            )
            self.assertGreater(disk["contractionTrials"][0]["contacts"], 0)
            self.assertEqual(disk["contractionTrials"][-1]["contacts"], 0)
            u, i = detach(x, f, disk)
            np.testing.assert_array_equal(u, v)
            np.testing.assert_array_equal(i, t)

    def test_invalid_rate_fails(self):
        v, t = barrel()
        for rate in (0, -1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                rounded(v, t, 1.0, attenuation=rate)
