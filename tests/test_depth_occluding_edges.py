"""An oblique silhouette must not become a depth ramp in a later camera."""

from pathlib import Path
import sys
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from depth.camera import Camera
from depth.occluding_edges import restore, split_patch
from depth.relief import mesh
from depth.occlusion import Shadow
from depth.section import raster_camera


class RangeEdges(unittest.TestCase):
    def test_blurred_occlusion_is_recovered_in_either_direction(self):
        for scale in [0.1, 1.0, 10.0]:
            for axis in (0, 1):
                pitch = 10.0 / scale
                span = 40.0 * scale
                camera = Camera(np.eye(3), pitch, [48.0, 48.0, 0.0])
                field = np.indices((97, 97))[axis]
                mask = np.ones_like(field, bool)
                z = np.float32(np.where(field < 48, 12.0 * scale, -12.0 * scale))
                blurred = cv2.GaussianBlur(z, (0, 0), 0.006 * pitch * span)
                n = np.zeros(z.shape + (3,), "f")
                n[:, :, 2] = 1.0
                target, zone = restore(camera, blurred, z, mask, n, span)
                self.assertTrue(zone.any())
                self.assertLess(float(np.max(abs(target - z))), scale)
                np.testing.assert_array_equal(target[~zone], blurred[~zone])

    def test_occlusion_cannot_bleed_around_missing_boundary_sample(self):
        # A diagonal discontinuity reaches the edge of a cropped sensor.
        # The missing sample connects the two sides in the old graph.
        y, x = np.indices((97, 97))
        mask = x < 74
        side = y - 0.69 * x
        source = np.float32(np.where(side >= 0, 18.0, -18.0))
        smooth = cv2.GaussianBlur(source, (0, 0), 3.0)
        n = np.zeros((*x.shape, 3), "f")
        n[..., 2] = 1.0
        for clipped in (1, 2, 3):
            mixed = (x >= 74 - clipped) & (abs(side) < 1.9)
            sample = mask & (x >= 68) & (x < 74 - clipped) & (abs(side) < 4)
            for sign in (-1, 1):
                raw = source.copy() * sign
                raw[mixed] = -2385.0
                for flip in (False, True):
                    cam = Camera(np.eye(3), 10.0, [48.0, 48.0, 0.0])

                    def rotate(field):
                        return field.T if flip else field

                    out, region = restore(
                        cam,
                        rotate(smooth * sign),
                        rotate(raw),
                        rotate(mask),
                        n,
                        50.0,
                        extend_clipped=True,
                    )
                    self.assertTrue(region[rotate(sample)].all())
                    self.assertLess(
                        float(np.max(abs(rotate(out)[sample] - sign * source[sample]))), 1.0
                    )
                    np.testing.assert_array_equal(out[~region], rotate(smooth * sign)[~region])

    def test_steep_plane_and_palette_speck_do_not_trigger(self):
        cam = Camera(np.eye(3), 8.0, [32.0, 32.0, 0.0])
        y, x = np.indices((65, 65))
        z = np.float32(x * 2.0)
        raw = z.copy()
        raw[9, 15] = -9000.0
        n = np.zeros(z.shape + (3,), "f")
        n[:] = np.array([-16.0, 0.0, 1.0]) / np.sqrt(257.0)
        target, zone = restore(cam, z, raw, np.ones_like(z, bool), n, 50.0)
        self.assertFalse(zone.any())
        np.testing.assert_array_equal(z, target)

    def test_no_projected_wall_or_change_to_prior_samples(self):
        f = Camera(np.eye(3), 4.0, [64.0, 64.0, 0.0])
        c = Camera(Rotation.from_euler("y", -32, degrees=True).as_matrix(), 4.0, [64.0, 64.0, 0.0])
        y, x = np.indices((129, 129))
        field = np.full(x.shape, 12.0)
        visible = (x > 1) & (x < 127) & (y > 1) & (y < 127)
        points, faces = mesh(field, visible, f)
        patch = (x >= 48) & (x <= 80) & (y >= 56) & (y <= 72)
        held, extra = mesh(np.where(x < 64, 3.0, -4.0), patch, c)
        q = np.float32(f.project(np.vstack((points, held))))
        t = np.uint32(np.vstack([faces, extra + len(points)]))
        n = np.full(q.shape, 127, np.uint8)
        prior = len(faces)
        p, k, colors = split_patch(f, c, patch.shape[::-1], (q, t, n), prior, patch)
        self.assertGreater(len(p), len(q))
        self.assertFalse(Shadow(f, patch.shape[::-1], q, faces).test(p, k[prior:]).any())
        np.testing.assert_array_equal(k[:prior], faces)
        np.testing.assert_array_equal(p[: len(q)], q)
        np.testing.assert_array_equal(colors[: len(q)], n)
        uv = c.project(f.unproject(p))
        self.assertLess(np.ptp(uv[k[prior:], 2], axis=1).max(), 1.0e-4)
        for factor in [1, 2, 4]:
            before = raster_camera(
                c,
                c.project(f.unproject(q)) * [factor, factor, 1],
                t[prior:],
                129 * factor,
                129 * factor,
            )[0]
            after = raster_camera(
                c, uv * [factor, factor, 1], k[prior:], 129 * factor, 129 * factor
            )[0]
            np.testing.assert_array_equal(before >= 0, after >= 0)


if __name__ == "__main__":
    unittest.main()
