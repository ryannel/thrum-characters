"""Directional occlusion tests with no captured geometry or face labels."""

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "pipeline"),
    str(ROOT / "proof/80-surface"),
    str(ROOT / ".cache/surface80/deps"),
]
from depth.camera import Camera
from depth.shell.occluding import outline, match_outline
from depth.shell.field import Exposure
from depth.shell.contour_layers import (
    associate,
    ordered,
    distinguish,
    reduce,
    Ordering,
    boundary_rows,
)


class TestContourLayers(unittest.TestCase):
    def make(self, unit=1.0, left=True, shift=0, flat=False):
        y, x = np.mgrid[:96, :128]
        if not left:
            x = x[:, ::-1]
        span = unit
        c = Camera(np.eye(3), 128.0 / unit, np.array([63.5, 47.5, 0.0]))
        domain = x >= 34
        valid = domain.copy()
        raw = np.where(x < 49, -1.2 * unit if not flat else unit * 0.12, unit * 0.12)
        raw = np.float32(raw)
        visible = x >= 49 + shift
        target = ordered(raw, valid, domain, c.scale, span)
        current = outline(visible, np.full_like(raw, 0.12 * unit), c.scale)
        return c, span, raw, domain, visible, current, target

    def test_foreground_edge_does_not_grow_to_cover_a_distant_layer(self):
        for unit in (0.02, 1.0, 120.0):
            for left in (True, False):
                c, span, z, domain, visible, model, target = self.make(unit, left)
                old = match_outline(model, target.outer, c, span)
                self.assertGreater(
                    np.average(np.abs(old[2]), weights=old[3]) / span, 0.05
                )
                report = {}
                p, n, d, w = associate(model, target, c, span, report=report)
                self.assertGreater(report["stepAssignments"], 0)
                self.assertLess(np.average(np.abs(d), weights=w) / span, 0.002)

    def test_both_polarities_pull_toward_the_near_moving_edge(self):
        for shift in (-5, 5):
            for left in (True, False):
                c, span, z, domain, visible, model, target = self.make(1.0, left, shift)
                p, n, d, w = associate(model, target, c, span)
                motion = np.average(n[:, 0] * d, weights=w)
                self.assertAlmostEqual(
                    motion * c.scale / shift, -0.94 if left else 0.94, delta=0.065
                )

    def test_a_real_smooth_extension_remains_authoritative(self):
        c, span, z, domain, visible, model, target = self.make(flat=True)
        p, n, d, w = associate(model, target, c, span)
        self.assertGreater(np.average(d, weights=w) / span, 0.05)
        p, n, d, w = associate(target.outer, target, c, span)
        np.testing.assert_array_equal(d, 0)
        self.assertGreater(w.sum(), 0.0)

    def test_a_correct_layered_object_retains_the_outer_edge(self):
        c, span, z, domain, visible, model, target = self.make()
        _, _, d, w = associate(target.outer, target, c, span)
        np.testing.assert_array_equal(d, 0.0)
        self.assertGreater(w.sum(), 0.0)

    def test_unmeasured_depth_does_not_become_a_zero_depth_surface(self):
        c, span, z, domain, visible, model, target = self.make()
        blank = reduce(z, np.zeros_like(domain), domain, c, span)
        self.assertIsNone(associate(model, blank, c, span))
        self.assertEqual(len(blank.jumps.xy), 0)

    def test_shape_placement_and_fine_fitting_use_the_same_layer(self):
        c, span, z, domain, visible, model, target = self.make()
        v = c.unproject(np.column_stack([model.xy, model.near]))
        guide = np.broadcast_to([-1.0, 0.0, 0.0], v.shape)
        d, w = distinguish(
            v, guide, c, target, span, np.full(len(v), 0.15), np.ones(len(v))
        )
        self.assertLess(np.max(np.abs(d)), 1.0e-6)
        np.testing.assert_allclose(w, 1.0, atol=0.00001)

    def test_fill_values_do_not_override_the_measured_occlusion(self):
        c, span, z, domain, visible, model, target = self.make()
        # A depth filter discarded the far band. Its replacement value
        # belongs to the near plane and is not an observed range.
        filled = np.full_like(z, 0.12)
        e = Exposure(
            "A",
            c,
            domain,
            filled,
            np.zeros((*domain.shape, 3)),
            visible,
            ordering=Ordering(z, domain),
        )
        report = {}
        p, n, d, w = boundary_rows(e, model, c, domain, filled, span, report=report)
        self.assertGreater(report["stepAssignments"], 0)
        self.assertLess(np.average(np.abs(d), weights=w), 0.002 * span)
        np.testing.assert_array_equal(e.valid, visible)
        np.testing.assert_array_equal(e.z, np.full_like(z, 0.12))

    def test_no_ordering_preserves_the_full_silhouette_vote(self):
        c, span, z, domain, visible, model, target = self.make()
        base = match_outline(model, outline(domain, z, c.scale), c, span)
        for hint in (None, Ordering(z, np.zeros_like(domain))):
            e = Exposure(
                "A", c, domain, z, np.zeros((*domain.shape, 3)), visible, ordering=hint
            )
            actual = boundary_rows(e, model, c, domain, z, span)
            for x, y in zip(actual, base):
                np.testing.assert_array_equal(x, y)

    def test_unrelated_or_nonfinite_ordering_fail_closed(self):
        c, span, z, domain, visible, model, target = self.make()
        with self.assertRaises(ValueError):
            Exposure(
                "A",
                c,
                domain,
                z,
                np.zeros((*domain.shape, 3)),
                visible,
                ordering=Ordering(z[:-1], domain[:-1]),
            )
        with self.assertRaises(ValueError):
            Ordering(z, np.ones_like(z))
        with self.assertRaises(ValueError):
            Ordering(np.where(domain, np.inf, z), domain)

    def test_same_size_cameras_have_independent_support(self):
        c, span, z, domain, *_ = self.make()
        visible = Ordering(z, domain)
        other = Ordering(np.full_like(z, 0.1), domain)
        mixed = visible.at(c, domain, span)
        self.assertGreater(len(mixed.jumps.xy), 0)
        self.assertIs(visible.at(c, domain, span), mixed)
        self.assertEqual(len(other.at(c, domain, span).jumps.xy), 0)
        self.assertEqual(len(visible.at(c, domain, span * 10).jumps.xy), 0)
