"""Keep single-surface silhouettes authoritative regardless of range bias."""

import unittest
from tests import test_surface_contour_layers as tests
import numpy as np
from depth.shell.occluding import match_outline
from paired_contour import associate, distinguish
from contour_layers import reduce


class TestPair(unittest.TestCase):
    make = tests.TestContourLayers.make

    def test_shifts_both_directions(self):
        for unit in (0.02, 1.0, 120.0):
            for left in (True, False):
                for shift in (-5, 0, 5):
                    c, span, z, domain, visible, model, target = self.make(
                        unit, left, shift
                    )
                    p, n, d, w = associate(model, target, c, span)
                    motion = np.average(n[:, 0] * d, weights=w)
                    self.assertAlmostEqual(
                        motion * c.scale, shift * (-0.94 if left else 0.94), delta=0.33
                    )
                    v = c.unproject(np.column_stack([model.xy, model.near]))
                    g = np.broadcast_to([-1.0 if left else 1.0, 0.0, 0.0], v.shape)
                    d, w = distinguish(
                        v, g, c, target, span, np.full(len(v), 0.15), np.ones(len(v))
                    )
                    np.testing.assert_allclose(d * c.scale, shift, atol=0.00001)

    def test_only_range_disagrees(self):
        for left in (True, False):
            c, span, z, domain, visible, model, target = self.make(1.0, left)
            for ok in (np.zeros_like(domain), domain):
                flat = reduce(np.full_like(z, -2.0), ok, domain, c, span)
                a = match_outline(model, flat.outer, c, span)
                b = associate(model, flat, c, span)
                for x, y in zip(a, b):
                    np.testing.assert_array_equal(x, y)
                v = c.unproject(np.column_stack([model.xy, model.near]))
                g = np.broadcast_to([-1.0 if left else 1.0, 0.0, 0.0], v.shape)
                d, w = distinguish(
                    v, g, c, flat, span, np.full(len(v), 0.15), np.ones(len(v))
                )
                np.testing.assert_array_equal(d, 0.15)
                np.testing.assert_array_equal(w, 1.0)

    def test_observed_correct_far_layer(self):
        c, span, z, domain, visible, model, target = self.make()
        a = match_outline(target.outer, target.outer, c, span)
        b = associate(target.outer, target, c, span)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
