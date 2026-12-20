"""An unseen strip can be resolved from above. No anatomy or feature labels."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from depth.accumulate import extend, lock, projective, seek
from depth.camera import Camera
from depth.mount import is_cut
from depth.occlusion import Shadow
from depth.relief import mesh
from depth.section import Portrait, raster_camera


def setup(unit=1.0, cone=False):
    base = np.array([32.0, 32.0, 0.0])
    pitch = 4.0 / unit
    first = Portrait(np.eye(3), pitch, base, [31.0, 34.0], 0.009 / unit if cone else 0.0)
    second = Portrait(
        Rotation.from_euler("y", -32, degrees=True).as_matrix(),
        pitch,
        base,
        [28.0, 30.0],
        0.006 / unit if cone else 0.0,
    )
    third = Camera(Rotation.from_euler("x", 90, degrees=True).as_matrix(), pitch, base)
    y, x = np.indices((65, 65))
    mask = (x >= 2) & (x <= 62) & (y >= 2) & (y <= 62)
    world, t = mesh(np.full(mask.shape, 2.0 * unit), mask, first)
    q = np.float32(first.project(world))
    colors = np.full(q.shape, [127, 127, 255], dtype=np.uint8)
    source = (q, t.astype("uint32"), colors)
    views = [("a", first, mask), ("b", second, mask)]
    patch = (y >= 19) & (y <= 27) & (x >= 24) & (x <= 40)
    field = np.full(mask.shape, -unit, dtype="f")
    directions = np.zeros((*mask.shape, 3), "f")
    directions[..., 2] = 1.0
    return source, views, third, patch, field, directions


class ThirdViewTests(unittest.TestCase):
    def test_projective_coefficients_include_both_intrinsics(self):
        for cone in (True, False):
            _, views, cam, *_ = setup(cone=cone)
            points = np.array([[0.2, -2.1, 3.8], [5.3, -1.2, -2.4], [2.0, 2.0, 0.4]])
            for lens in [views[0][1], views[1][1], cam]:
                xyzh = np.c_[points, np.ones(len(points))] @ projective(lens).T
                xyzh[:, :2] /= xyzh[:, 3:]
                np.testing.assert_allclose(xyzh[:, :3], lens.project(points), atol=1.0e-7)

    def test_unseen_strip_is_recovered_without_changing_either_view(self):
        for unit in (0.25, 1.0, 4.0):
            for cone in (False, True):
                prior, views, cam, patch, field, n = setup(unit, cone)
                first = views[0][1]
                before = tuple(arr.copy() for arr in prior)
                with redirect_stdout(StringIO()):
                    after = extend(
                        first, cam, prior, views, patch, field, n, 8.0 * unit, len(prior[1])
                    )
                for a, b in zip(before, after):
                    np.testing.assert_array_equal(a, b[: len(a)])
                q, t, _ = after
                self.assertGreater(len(t), len(prior[1]))
                hidden = Shadow(first, patch.shape[::-1], *prior[:2])
                self.assertFalse(hidden.test(q, t[len(prior[1]) :]).any())
                for _, c, _ in views:
                    for m in (1, 2):

                        def render(surface):
                            v, faces, _ = surface
                            pix = c.project(first.unproject(v)) * [m, m, 1]
                            return raster_camera(c, pix, faces, 64 * m + 1, 64 * m + 1)

                        h, _, z = render(before)
                        j, _, d = render(after)
                        np.testing.assert_array_equal(h, j)
                        np.testing.assert_array_equal(z, d)
                h, _, d = raster_camera(cam, cam.project(first.unproject(q)), t, 65, 65)
                self.assertEqual(int(((h >= 0) ^ patch).sum()), 0)
                np.testing.assert_allclose(d[patch], field[patch], atol=unit * 1.0e-5)

    def test_a_second_camera_can_veto_an_otherwise_allowed_ray(self):
        q, views, cam, *_ = setup()
        one = lock(views[0][1], q, views[:1])
        two = lock(views[0][1], q, views)
        xy = np.array([[54.0, 20.0], [32.0, 26.0], [32.0, 55.0]])

        def test(h):
            return np.isfinite(seek(cam, xy, np.zeros(3), h, -1.0, 1.0, stride=0.1))

        np.testing.assert_array_equal(test(one), [True, True, False])
        np.testing.assert_array_equal(test(two), [False, True, False])
        with self.assertRaises(ValueError):
            seek(cam, xy, np.zeros(3), two, -1.0, 1.0, stride=0.0)
        with self.assertRaises(ValueError):
            seek(cam, xy[:-1], np.zeros(3), two, -1.0, 1.0)

    def test_incompatible_surface_does_not_replace_an_observation(self):
        prior, views, cam, patch, field, n = setup()
        # For this camera the image row fixes world z. Rows 49–57
        # are strictly in front of the earlier plane at z=2.
        bad = np.roll(patch, 30, axis=0)
        with redirect_stdout(StringIO()):
            result = extend(views[0][1], cam, prior, views, bad, field, n, 8.0, len(prior[1]))
        self.assertIs(result, prior)

    def test_right_patch_must_fit_beneath_all_three_earlier_views(self):
        # Front sheet plus a horizontal shelf. A ray approaching from the
        # opposite side may enter the space below the shelf but never its top.
        from depth.section import Sensor

        for size in (0.25, 1.0, 4.0):
            initial, views, overhead, patch, field, n = setup(size, cone=True)
            f = views[0][1]
            middle = np.array([32.0, 32.0, 0.0])
            top = Sensor(overhead.R, overhead.scale, middle, middle[:2], 0.0, 1.03)
            side = Portrait(
                Rotation.from_euler("y", 90, degrees=True).as_matrix(),
                f.scale,
                middle,
                middle[:2],
                0.0,
            )
            nt = len(initial[1])
            with redirect_stdout(StringIO()):
                previous = extend(f, top, initial, views, patch, field, n, 8.0 * size, nt)
            self.assertGreater(len(previous[1]), nt)
            committed = [*views, ("c", top, patch)]
            y, x = np.indices(patch.shape)
            goal = np.full_like(field, 1.25 * size)
            safe = (x >= 22) & (x <= 25) & (y >= 40) & (y <= 44)
            opposed = np.roll(safe, -16, axis=0)

            def add_to(history, area):
                with redirect_stdout(StringIO()):
                    return extend(
                        f,
                        side,
                        previous,
                        history,
                        area,
                        goal,
                        n,
                        8.0 * size,
                        nt,
                        tangents=True,
                        reconcile=True,
                        blend=0.055 * 8.0 * size,
                        damp=0.6,
                    )

            # Verify that this conflict is introduced by the third camera only.
            self.assertGreater(len(add_to(views, opposed)[1]), len(previous[1]))
            self.assertIs(add_to(committed, opposed), previous)
            result = add_to(committed, safe | opposed)
            self.assertGreater(len(result[1]), len(previous[1]))
            for a, b in zip(previous, result, strict=True):
                np.testing.assert_array_equal(a, b[: len(a)])
            for _, camera, _ in committed:
                for scale in (1, 2):

                    def raster(surface):
                        q, t, _ = surface
                        uv = camera.project(f.unproject(q)) * [scale, scale, 1]
                        return raster_camera(camera, uv, t, 64 * scale + 1, 64 * scale + 1)

                    h, _, depth = raster(previous)
                    current, _, after = raster(result)
                    np.testing.assert_array_equal(current, h)
                    np.testing.assert_array_equal(after, depth)
            q, t, _ = result
            hits, _, depth = raster_camera(side, side.project(f.unproject(q)), t, 65, 65)
            np.testing.assert_array_equal(hits >= len(previous[1]), safe)
            np.testing.assert_allclose(depth[safe], goal[safe], atol=size * 1e-5)

    def test_round_boundaries_are_not_crop_constraints(self):
        y, x = np.indices((65, 65))
        disk = (x - 32) ** 2 + (y - 32) ** 2 <= 30**2
        self.assertFalse(is_cut(disk, 4))
        self.assertTrue(is_cut(disk & (y <= 40), 4))
        self.assertFalse(is_cut(np.zeros_like(disk), 4))
