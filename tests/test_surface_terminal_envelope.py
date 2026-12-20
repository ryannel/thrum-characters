"""Visible lower edge of a closed object, including hidden and crossing arcs."""

from dataclasses import replace
import unittest
import numpy as np
from tests.test_surface_finish import barrel, plate
from depth.section import Sensor
from depth.shell.boundary import loop
from depth.shell.turns import bends
from terminal_envelope import envelope, row_terms, move, fit


def closed(v, t, rim):
    # Triangulate just the opening, preserving the skin vertex coordinates.
    center = v[rim].mean(0)
    return (
        np.vstack([v, center]),
        np.int32(
            np.vstack(
                [t, np.column_stack([np.roll(rim, -1), rim, np.full(len(rim), len(v))])]
            )
        ),
    )


def setup(scale=1.0, slope=(0.14, 0.11), offset=0.0, shrink=1.0):
    v, t = barrel(120, 25)
    rim = loop(t, len(v))
    phase = np.linspace(0.0, 1.0, 25).repeat(120)
    xy = v[:-1, [0, 2]]
    xy /= np.linalg.norm(xy, axis=1)[:, None]
    xy *= np.linspace(0.65, 0.37, 25).repeat(120)[:, None]
    v[:-1, 0], v[:-1, 2] = xy.T
    v[:-1, 1] = (1 - phase) * (-0.63 + xy @ np.array(slope)) + phase * 0.67
    v *= scale
    x, f = closed(v, t, rim)
    cams = [plate(str(a), scale, a, x, f) for a in range(0, 360, 45)]
    wrong = v.copy()
    wrong[:-1, 1] += scale * (1 - phase) * offset
    wrong[:-1, 0] *= 1 + (1 - phase) * (shrink - 1)
    return wrong, t, rim, cams, v


class TerminalTests(unittest.TestCase):
    def test_lower_edge_switches_layer_at_both_yaw_signs(self):
        points = np.array([[0.0, 2.0], [10.0, 6.0], [10.0, 3.0], [0.0, 5.0]])
        for p in (points, points[::-1]):
            x, y, *_ = envelope(p, 11)
            idx = (x > 0) & (x < 10)
            expected = np.maximum(2 + 0.4 * x, 5 - 0.2 * x)
            np.testing.assert_allclose(y[idx], expected[idx])
            np.testing.assert_array_equal(x[idx], np.arange(1, 10))

    def test_far_side_determines_the_edge_of_a_closed_cut(self):
        for size in [0.03, 1.0, 62.5]:
            p, t, rim, cams, truth = setup(size, offset=-0.11)
            dx, stats = move(p, t, cams, size)
            got = p + dx
            measured = np.abs((got[rim, 1] - truth[rim, 1]) * 121 / size)
            self.assertLess(float(np.median(measured)), 1.0)
            self.assertLess(float(np.max(measured)), 2.0)
            self.assertGreater(float(bends(got, t).min()), 0.0)
            np.testing.assert_array_equal(dx[p[:, 1] > 0.5 * size], 0.0)
            self.assertEqual(len(stats["views"]), len(cams))

    def test_clean_closed_shape_unchanged(self):
        v, t, rim, cams, truth = setup()
        for images in (cams, list(reversed(cams))):
            dx, _ = move(v, t, images, 1.0)
            np.testing.assert_array_equal(dx, 0.0)

    def test_clipped_frame_is_not_a_height_observation(self):
        v, t, rim, cams, _ = setup()
        m = cams[0].domain.copy()
        m[-1, 40:140] = True
        a = replace(cams[0], domain=m)
        columns, *_ = row_terms(v[rim], a)
        self.assertFalse(np.any((columns >= 40) & (columns < 140)))

    def test_jacobian_at_a_perspective_envelope(self):
        v, t, rim, cams, truth = setup()
        e = cams[0]
        c = Sensor(e.camera.R, e.camera.scale, e.camera.offset, [102, 108], 0.067, 1.1)
        e = replace(e, camera=c)
        p = v[rim]
        x, err, ii, w, jac = row_terms(p, e)
        d = np.random.default_rng(42).standard_normal(p.shape)
        pred = (jac * d[ii]).sum(2).sum(1)
        step = 1.0e-6
        xx, ee, *_ = row_terms(p + step * d, e)
        np.testing.assert_array_equal(x, xx)
        np.testing.assert_allclose((ee - err) / step, pred, rtol=0.002, atol=0.0002)

    def test_no_independent_views(self):
        v, t, rim, cams, _ = setup()
        with self.assertRaises(ValueError):
            fit(v[rim], cams[:1] * 4, 1.0)
