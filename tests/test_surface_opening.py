"""Calibrated pixels of a cylinder with a known terminal cut."""

import unittest
from dataclasses import replace
import numpy as np
from tests.test_surface_finish import barrel, plate
from depth.shell.cuff import Termination
from opening_fit import recover, supports


def cylinder(scale, lead, slope):
    x, t = barrel(256, 25)
    for i in range(25):
        bottom = x[i * 256 : (i + 1) * 256]
        bottom[:, [0, 2]] *= 0.62 / np.linalg.norm(
            bottom[:, [0, 2]], axis=1, keepdims=True
        )
        bottom[:, 1] = (1.0 - i / 24.0) * (
            lead + slope @ bottom[:, [0, 2]].T
        ) + i / 24 * 0.70
    cams = [plate(str(a), scale, a, x * scale, t) for a in range(0, 360, 45)]
    return cams


def old_opening(scale):
    return Termination(
        np.zeros(2),
        np.full(2, 0.62 * scale),
        np.array([1.0]),
        np.array([-0.44 * scale]),
        -0.32 * scale,
        scale,
    )


class TestTerminalOutline(unittest.TestCase):
    def test_both_a_level_and_slanted_cut_are_recovered_to_a_half_pixel(self):
        theta = np.arange(360) * np.pi / 180.0
        for scale in [1.0, 50.0]:
            for lead, slope in [
                (-0.55, np.array([-0.10, 0.14])),
                (-0.68, np.array([0.0, 0.0])),
            ]:
                with self.subTest(scale=scale, slope=slope):
                    cams = cylinder(scale, lead, slope)
                    c = old_opening(scale)
                    levels = recover(c, cams)
                    expect = scale * (
                        lead
                        + 0.62 * (slope[0] * np.cos(theta) + slope[1] * np.sin(theta))
                    )
                    error = (
                        (replace(c, level=levels).height(theta) - expect) * 121 / scale
                    )
                    self.assertLessEqual(np.max(abs(error)), 0.5)

    def test_estimated_range_cannot_move_a_trusted_outline(self):
        cams = cylinder(1.0, -0.62, np.array([0.12, -0.06]))
        c = old_opening(1.0)
        bad = [replace(e, z=e.z * 5.0 + 1.0) for e in cams]
        np.testing.assert_array_equal(recover(c, cams), recover(c, bad))

    def test_cropped_or_invisible_rays_supply_no_height(self):
        cams = cylinder(1.0, -0.62, np.array([0.12, -0.06]))
        domain = cams[0].domain.copy()
        domain[-1, 80:140] = True
        [(cam, edge, valid)] = supports([replace(cams[0], domain=domain)])
        self.assertFalse(valid[80:140].any())
        self.assertFalse(valid[0])
        self.assertTrue(valid.any())

    def test_repeated_cameras_do_not_establish_a_cut(self):
        cams = cylinder(1.0, -0.6, np.zeros(2))
        with self.assertRaisesRegex(ValueError, "independent"):
            recover(old_opening(1.0), cams[:2] * 3)

    def test_only_the_tangent_points_constrain_width(self):
        from depth.shell.terminal import circle, fit_contours

        theta = np.arange(720) * np.pi / 360.0
        slopes = [np.zeros(2), np.array([0.13, -0.1])]
        for scale in [0.03, 1.0, 62.5]:
            for slope in slopes:
                cams = cylinder(scale, -0.65, slope)
                for radius in [0.47, 0.62, 0.75]:
                    with self.subTest(scale=scale, slope=slope, radius=radius):
                        start = replace(
                            old_opening(scale), radii=np.full(2, scale * radius)
                        )
                        result = fit_contours(start, cams)
                        xz, y = result.coordinates(circle(theta))
                        xerror = (
                            (np.linalg.norm(xz, axis=1) - 0.62 * scale) * 121 / scale
                        )
                        yerror = (y + 0.65 * scale - xz @ slope) * 121 / scale
                        self.assertLessEqual(np.max(abs(xerror)), 0.5)
                        self.assertLessEqual(np.max(abs(yerror)), 0.5)

    def test_oblique_extrema_move_as_the_shape_changes(self):
        from depth.shell.terminal import circle, fit_contours

        x, t = barrel(256, 25)
        for i in range(25):
            b = x[i * 256 : (i + 1) * 256]
            b[:, [0, 2]] *= [0.507, 0.724] / np.linalg.norm(
                b[:, [0, 2]], axis=1, keepdims=True
            )
            b[:, 1] = (1.0 - i / 24.0) * (
                -0.61 + b[:, [0, 2]] @ [0.14, -0.07]
            ) + i / 24.0 * 0.65
        cams = [plate(str(a), 1.0, a, x, t) for a in range(0, 360, 45)]
        start = replace(old_opening(1.0), radii=np.full(2, 0.63))
        fit = fit_contours(start, cams)
        xz, y = fit.coordinates(circle(np.arange(720) * np.pi / 360.0))
        loop = np.column_stack([xz[:, 0], y, xz[:, 1]])
        for e in cams:
            want = e.camera.project(x)[:, 0]
            seen = e.camera.project(loop)[:, 0]
            self.assertLessEqual(abs(want.max() - seen.max()), 0.5)
            self.assertLessEqual(abs(want.min() - seen.min()), 0.5)
