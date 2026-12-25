import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.entrance import Chamber, Surface, transmit, norm, domes
from harness.stage import Lens
from harness.corneal_lid import Support, carry
from inspection.entrance_pupil import width, seat


def rings():
    polar = np.arange(48) * 2 * np.pi / 48.0
    rr = np.array([1.5, 4.0, 6.0, 8.0])[:, None]
    p = np.stack(
        [
            rr * np.cos(polar),
            rr * np.sin(polar),
            np.sqrt(144.0 - (rr + 0 * polar) ** 2),
        ],
        2,
    ).reshape(-1, 3)
    v = np.vstack([[0.0, 0.0, 12.0], p])
    a = np.arange(1, len(v) - 48)
    b = a + np.where(a % 48 == 0, -47, 1)
    t = np.vstack(
        [
            np.c_[a[:48] * 0, a[:48], b[:48]],
            np.c_[a, a + 48, b],
            np.c_[b, a + 48, b + 48],
        ]
    )
    part = np.r_[np.full(48, 4), np.tile(np.repeat([3, 3, 2], 48), 2)]
    n = len(v)
    return np.vstack([v + [31.0, 0, 0], v - [31.0, 0, 0]]), SimpleNamespace(
        tri=np.vstack([t, t + n]), part=np.tile(part, 2)
    )


class EntrancePupil(unittest.TestCase):
    def test_sag_and_intersection(self):
        for k in (-1.0, -0.15, 0.0):
            s = Surface(7.77, k, 0.52)
            x = np.linspace(0, 6.3, 18)
            origin = np.c_[x, np.zeros_like(x), 19 + x]
            p, n, hit = s.cross(origin, np.tile([0.0, 0.0, -1.0], (len(x), 1)))
            self.assertTrue(hit.all())
            np.testing.assert_allclose(p[:, 2], -s.sag(x) - s.depth, atol=1.0e-10)
            np.testing.assert_allclose(norm(n), 1.0, atol=1.0e-10)
            self.assertTrue(np.all(n[:, 2] > 0.5))
        self.assertFalse(
            s.cross(np.array([18.0, 0.0, 11.0]), np.array([0.0, 0.0, -1.0]))[2]
        )
        with self.assertRaises(ValueError):
            s.sag(20.0)

    def test_refraction_and_total_internal_reflection(self):
        d = np.array([0.6, 0.0, -0.8])
        n = np.array([0.0, 0.0, 1.0])
        q, k = transmit(d, n, 1.0, 1.376)
        self.assertTrue(k)
        self.assertAlmostEqual(norm(q), 1.0)
        self.assertAlmostEqual(1.376 * q[0], 0.6)
        back, ok = transmit(-q, -n, 1.376, 1.0)
        self.assertTrue(ok)
        np.testing.assert_allclose(back, -d, atol=1.0e-10)
        self.assertFalse(transmit(np.array([0.8, 0.0, 0.6]), -n, 1.376, 1.0)[1])

    def test_stop_round_trip(self):
        m = Chamber()
        ray = m.trace([0, 0, 15], [0.0, 0.0, -1.0])
        self.assertTrue(ray.passed)
        np.testing.assert_allclose(ray.iris, 0.0, atol=1.0e-10)
        self.assertTrue(1.27 < m.stop_radius(1.45) < 1.30)
        self.assertAlmostEqual(Chamber(cornea=1.0, aqueous=1.0).stop_radius(1.55), 1.55)
        self.assertFalse(m.trace([0, 0, 10.0], [0, 0, 1.0]).passed)
        with self.assertRaises(ValueError):
            m.trace([1.0, 2.0, 3.0], [0.0, 0.0, 0.0])

    def test_pupil_stays_visible_at_oblique_angles(self):
        m = Chamber()
        k = m.stop_radius(1.45)
        u, v = np.meshgrid(np.arange(-1.0, 5.0, 0.04), np.arange(-2.0, 2.0, 0.04))
        for angle in (30.0, 60.0, 80.0):
            a = np.radians(angle)
            d = np.array([np.sin(a), 0, np.cos(a)])
            p = (
                u[..., None] * [np.cos(a), 0.0, -np.sin(a)]
                + v[..., None] * [0.0, 1.0, 0.0]
                + 25.0 * d
            )
            rays = m.trace(p, np.broadcast_to(-d, p.shape))
            mask = (
                rays.passed
                & (norm(rays.iris) <= k)
                & (norm(rays.point[..., :2]) < 6.15)
            )
            w = width(mask, 0.04)
            self.assertLess(abs(w["ratio"] - np.cos(a / 1.12)), 0.05)
            self.assertGreater(w["ratio"], np.cos(a))

    def test_motion_covariance_and_material_order(self):
        v, m = rings()
        moved, caps = domes(m, v)
        left = caps["L"]
        self.assertAlmostEqual(left.radius, 6.0)
        self.assertAlmostEqual(left.entrance, 1.5)
        self.assertGreater(moved[0, 2], 13.0)
        rot = Rotation.from_rotvec([0.14, -0.3, 0.07]).as_matrix()
        delta = np.array([1.0, -20.0, 1.0])
        f = SimpleNamespace(tri=m.tri[::-1], part=m.part[::-1])
        turned, bank = domes(f, v @ rot + delta)
        np.testing.assert_allclose(moved @ rot + delta, turned, atol=1.0e-9)
        np.testing.assert_allclose(bank["L"].axes, left.axes @ rot, atol=1.0e-9)
        retracted, c = seat(m, v, 0.91)
        np.testing.assert_allclose(retracted, moved - [0.0, 0.0, 0.91], atol=1.0e-9)
        unsupported = SimpleNamespace(tri=m.tri, part=np.minimum(m.part, 3))
        with self.assertRaises(ValueError):
            domes(unsupported, v)

    def test_physical_camera(self):
        v, m = rings()
        cap = domes(m, v)[1]["L"]
        for distance in (0.0, 0.001):
            c = Lens(
                np.array([1024, 1024]),
                np.eye(3),
                cap.center,
                25.0,
                np.array([511.5, 511.5]),
                distance,
            )
            pts = np.array([[511.5, 511.5], [547.0, 511.5], [552.0, 511.5]])
            rays, r = cap.sample(c, pts)
            np.testing.assert_array_equal(rays, [True, True, False])
        bad = Chamber()
        with self.assertRaises(ValueError):
            bad.stop_radius(0.1)
        with self.assertRaises(ValueError):
            width(np.ones((8, 8)), 0.1)

    def test_clearance_envelope_is_local_monotone_and_includes_surface(self):
        v, m = rings()
        a, c = domes(m, v)
        cap = c["R"]
        k = Support.envelope(v, cap)
        p = v[cap.ids] - cap.center
        push = k.push(p, cap.axes[2])
        dz = (a[cap.ids] - v[cap.ids]) @ cap.axes[2]
        self.assertGreater(np.min(push @ cap.axes[2] - dz), 0.01)
        z = np.linspace(-30.0, 30.0, 1000)
        q = z[:, None] * cap.axes[2]
        moved = q + k.push(q, cap.axes[2])
        self.assertTrue(np.all(np.diff(moved[:, 2]) > 0.0))
        np.testing.assert_array_equal(q[abs(z) > 16], moved[abs(z) > 16])
        with self.assertRaises(ValueError):
            Support(4.0, 3.0)
