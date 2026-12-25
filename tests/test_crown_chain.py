"""Paired synthetic arches with known spacing and contact normals."""

from pathlib import Path
import sys
import unittest
from itertools import product
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.crown_chain import Chain, Layout, Spacing, split
from harness.paired_bite import support, transfer, separate, contact_pairs
from harness.opposing_arch import Bearing, Opponent
from harness.dental_surface import Arch
from inspection.contacts import Contacts

BOX = np.array(list(product([-1.0, 1.0], repeat=3)))
FACES = ConvexHull(BOX).simplices


def forms(gum=True):
    """Trapezoid of small separated cubes, in world space with a large offset."""
    xyz = []
    labels = []
    for side in (-1, 1):
        for j in range(7):
            a = 0.21 * (j + 0.5)
            center = [side * 26.0 * np.sin(a), 0.3 * j, -26.0 * (1.0 - np.cos(a))]
            xyz.append(BOX * [1.8, 2.4, 1.55] + center)
            labels.append(side * (j + 1))
    if gum:
        xyz.append(BOX * [17.0, 1.0, 7.0] + [0.0, 3.8, -7.0])
        labels.append(0)
    t = np.vstack([FACES + i * 8 for i in range(len(xyz))])
    return np.vstack(xyz) + [12.0, 1640.0, 106.0], t, np.repeat(labels, len(FACES))


class CrownTests(unittest.TestCase):
    def setUp(self):
        self.v, self.t, self.lab = forms()
        self.m = Chain(self.v, self.t, self.lab, mode="lift")

    def test_identity_gum_and_global(self):
        m = self.m
        b = m.coefficients()
        np.testing.assert_allclose(m.apply(b), self.v, atol=1.0e-9)
        b[:3] = [0.1, -0.4, 0.2]
        np.testing.assert_allclose(m.apply(b), self.v + 3 * b[:3], atol=1.0e-9)
        b[4] = 1.0
        c = m.layout.origin
        np.testing.assert_allclose(
            m.apply(b),
            (self.v - c) @ Rotation.from_rotvec(0.09 * b[3:6]).as_matrix().T
            + c
            + 3 * b[:3],
            atol=1.0e-9,
        )
        self.assertTrue(np.all(m.layout.owners[-8:] == 0))

    def test_material_jacobian(self):
        m = self.m
        b = np.linspace(-0.71, 1.0, len(m.names))
        h = 2.0e-6
        d = np.random.default_rng(42).normal(size=len(b))
        D = (m.apply(b + d * h) - m.apply(b - d * h)) / (2 * h)
        np.testing.assert_allclose(m.derivative(b) @ d, D, atol=3.0e-6, rtol=3.0e-6)

    def test_turn_rigid_and_lift_bounded(self):
        for name in ("turn", "scale", "lift"):
            m = Chain(self.v, self.t, self.lab, mode=name, cap=0.08)
            b = np.linspace(-2.0, 4.0, len(m.names))
            M = m.matrices(b)[:, :3]
            s = np.linalg.svd(M, compute_uv=False)
            self.assertTrue(np.all(abs(s - 1.0) <= 0.08001))
            if name == "turn":
                np.testing.assert_allclose(s, 1.0, atol=1.0e-10)
            for i, j in zip(m.gaps.left, m.gaps.right, strict=True):
                x = m.apply(b).reshape(-1, 8, 3)
                self.assertGreater(split(x[i], x[j])[1], 0.0)

    def test_transport_to_other_origin(self):
        low = Layout.from_mesh(self.v + [0.0, -9.0, -1.0], self.t, self.lab)
        m = self.m
        b = m.coefficients()
        b[:6] = [0.5, 0.1, -0.3, 0.3, 0.2, -0.25]
        c = m.layout.origin
        predicted = (
            (self.v + [0.0, -9.0, -1.0] - c)
            @ Rotation.from_rotvec(0.09 * b[3:6]).as_matrix().T
            + c
            + 3 * b[:3]
        )
        np.testing.assert_allclose(transfer(m, b, low), predicted, atol=1.0e-8)

    def test_reorient_lower_independently_at_bind(self):
        from scipy.spatial.distance import pdist

        low = Layout.from_mesh(
            (self.v - self.v.mean(0)) * [0.84, 0.77, 0.94]
            + self.v.mean(0)
            + [0.0, -9.0, -1.0],
            self.t,
            self.lab,
        )
        b = np.linspace(-0.9, 1.8, len(self.m.names))
        b[6] = 2.0
        before = transfer(self.m, b, low) + [0.23, -0.33, 0.15]
        solver = Opponent(low, before, self.m, b)
        baseline, g = solver.solve(Bearing())
        np.testing.assert_allclose(baseline, before, atol=1.0e-8)
        np.testing.assert_allclose(g, solver.support.gap, atol=1.0e-7)
        for exact in (False, True):
            q, gaps = solver.solve(Bearing(0.5, 0.8, 0.025, 0.045, 0.27, 1.3, exact))
            self.assertTrue(np.all(gaps >= solver.support.gap - 3.0e-6))
            if exact:
                np.testing.assert_allclose(gaps, solver.support.gap, atol=1.0e-8)
            self.assertGreater(abs(q - before).max(), 0.05)
            self.assertGreater(abs((q - before)[low.owners == 0]).max(), 0.01)
            for k in low.slots:
                mask = low.owners == k
                np.testing.assert_allclose(
                    pdist(q[mask]), pdist(before[mask]), atol=1.0e-9
                )
            for i, j, margin in zip(
                solver.support.left, solver.support.right, gaps, strict=True
            ):
                x, y = [q[low.owners == low.slots[t]] for t in (i, j)]
                self.assertGreaterEqual(split(x, y)[1] + 1.0e-6, margin)
        np.testing.assert_allclose(
            transfer(self.m, b, low) + [0.23, -0.33, 0.15], before
        )

    def test_changed_lower_crown_needs_separate_fit(self):
        low = Layout.from_mesh(self.v, self.t, self.lab)
        b = self.m.coefficients()
        p = transfer(self.m, b, low)
        p[0, 2] += 0.01
        with self.assertRaisesRegex(ValueError, "baseline"):
            Opponent(low, p, self.m, b)
        for d in (dict(central=1.2), dict(tip=np.nan), dict(depth=0), dict(exact=1)):
            with self.assertRaises(ValueError):
                Bearing(**d)

    def test_reject_overlaps_and_bad_layout(self):
        x = self.v.copy()
        x[:8] = x[8:16] + [0.4, 0.1, 0.0]
        with self.assertRaises(ValueError):
            Spacing(Layout.from_mesh(x, self.t, self.lab))
        with self.assertRaises(ValueError):
            Layout.from_mesh(self.v, self.t, np.where(self.lab == 3, 5, self.lab))
        with self.assertRaises(ValueError):
            self.m.apply(np.zeros(4))
        with self.assertRaises(ValueError):
            self.m.matrices(self.m.coefficients() * np.nan)
        with self.assertRaises(ValueError):
            Chain(self.v, self.t, self.lab, cap=1.1)


class OpposingTests(unittest.TestCase):
    def setUp(self):
        v = np.vstack([BOX, BOX + [0.03, -2.1, 0.16]])
        t = np.vstack([FACES, FACES + 8])
        self.a = Arch(
            np.arange(16),
            v,
            t,
            np.repeat([5, 6], 12),
            np.repeat([-1, 19], 12),
            np.repeat([False, True], 8),
        )

    def test_deepest_of_two_poses(self):
        a = self.a
        pos = a.rest.copy()
        pos[8:, 1] += 0.15
        trial = a.rest.copy()
        trial[8:, 1] += 0.30
        with Contacts(a.rest, a.tri) as tree:
            q, x, c = separate(
                a, tree, trial, {"rest": a.rest, "occluded": pos}, margin=0.05
            )
            self.assertEqual(c, 2)
            np.testing.assert_allclose(x, [0.0, -0.40, 0.0], atol=1.0e-6)
            np.testing.assert_array_equal(q[:8], trial[:8])
            for s in [a.rest, pos]:
                self.assertFalse(
                    any(len(h) for h in contact_pairs(a, tree, s + (q - a.rest)))
                )
            with self.assertRaises(ValueError):
                separate(a, tree, trial, {"rest": a.rest}, limit=0.1)
            with self.assertRaises(ValueError):
                separate(a, tree, trial, {})

    def test_turned_jaw_uses_bind_frame(self):
        a = self.a
        R = Rotation.from_euler("x", 0.25).as_matrix()
        p = a.rest.copy()
        p[8:] = BOX @ R + [0.12, -2.1, 0.04]
        with Contacts(a.rest, a.tri) as tree:
            q, x, c = separate(a, tree, a.rest, {"turned": p}, margin=0.04)
            self.assertGreater(c, 0)
            n, g = support(p[8:], p[:8])
            np.testing.assert_allclose(x @ R, n * (0.04 - g), atol=1.0e-6)
            self.assertFalse(len(tree.pairs(p + a.motion(q - a.rest, R))))

    def test_support_is_translation_invariant(self):
        a = self.a
        for offset in [0.0, 1234.0]:
            n, g = support(BOX + offset + [0.15, -1.7, -0.2], BOX + offset)
            np.testing.assert_allclose(n, [0.0, -1.0, 0.0], atol=1.0e-7)
            self.assertAlmostEqual(g, -0.30)
        with self.assertRaises(ValueError):
            support(BOX[:3], BOX)


if __name__ == "__main__":
    unittest.main()
