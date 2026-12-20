"""An extension should close just one opening, not cut unrelated geometry."""

from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / ".cache/surface80/deps")]
from depth.shell.clip import attachment_crop, crop
from depth.shell.surface import topology
from depth.shell.boundary import loop


def sample(dip=True):
    """Single open sheet. The edge drops below a cut, an interior fold may too."""
    y, x = np.mgrid[-4:5, -4:5]
    z = np.where((abs(y) == 4) | (abs(x) == 4), -1.0, 1.0)
    if dip:
        z[3:5, 3:5] = -0.5
    i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    f = np.vstack(
        [np.column_stack([i, i + 1, i + 9]), np.column_stack([i + 1, i + 10, i + 9])]
    )
    return np.column_stack([x.ravel(), y.ravel(), z.ravel()]), f


class AttachmentClip(unittest.TestCase):
    def test_numeric_identity_at_one_open_end(self):
        v, t = sample(False)
        x, y = crop(v, t, 2, 0.0)
        a, b, r, info = attachment_crop(v, t, 2, 0.0)
        np.testing.assert_array_equal(x, a)
        np.testing.assert_array_equal(y, b)
        np.testing.assert_array_equal(r, loop(y, len(x)))
        self.assertEqual(info, dict(components=1, retained=0))

    def test_hanging_piece_is_kept_with_its_triangles(self):
        rng = np.random.default_rng(16)
        for span in [0.03, 1.0, 62.5]:
            for axis in range(3):
                v, t = sample()
                idx = rng.permutation(len(v))
                v = np.roll(v[np.argsort(idx)], axis - 2, axis=1) * span
                t = idx[t]
                p, f = crop(v, t, axis, 0.0)
                with self.assertRaisesRegex(ValueError, "More than one opening"):
                    loop(f, len(p))
                a, b, r, info = attachment_crop(v, t, axis, 0.0)
                self.assertEqual(info, dict(components=2, retained=4))
                self.assertTrue(np.all(a[r, axis] == 0.0))
                self.assertTrue(np.all(np.linalg.norm(a[r], axis=1) >= 3.0 * span))
                skin = topology(a, b)
                self.assertEqual(
                    (
                        skin["components"],
                        skin["euler"],
                        skin["degenerate"],
                        skin["badEdges"],
                    ),
                    (1, 1, 0, len(r)),
                )

                def whole_faces(x, f):
                    return sorted(
                        tuple(x[tri].ravel())
                        for tri in f
                        if np.any(x[tri, axis] < 0)
                        and np.max(np.abs(x[tri])) < 4 * span
                    )

                self.assertEqual(whole_faces(v, t), whole_faces(a, b))

    def test_does_not_close_a_hole_or_cross_existing_boundary(self):
        v, t = sample()
        with self.assertRaises(ValueError):
            attachment_crop(v, np.delete(t, 27, axis=0), 2, 0.0)
        with self.assertRaisesRegex(ValueError, "original boundary"):
            attachment_crop(v, t, 2, -1.0)
