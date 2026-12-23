"""Anatomical and contact primitives, independent of protected study inputs."""

import sys
import unittest
from pathlib import Path
import tempfile
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.socket import triangle_nearest
from harness.optics import shell
from harness.surface import adjacency
from harness.dental import lower_motion, arches
from harness.differential import rotation_edges, support
from harness.correctives import Frames


class Socket(unittest.TestCase):
    def test_triangle_and_edges(self):
        faces = np.array(
            [
                [[-1, -1, 2], [1, -1, 2], [0, 2, 2]],
                [[1, 1, 1], [3, 1, 1], [1, 2, 2]],
                [[1, 1, 0], [1, -1, 0], [1, -1, 0]],
                [[1, 1, 1]] * 3,
            ],
            float,
        )
        nearest, w = triangle_nearest(faces)
        np.testing.assert_allclose(
            nearest, [[0, 0, 2], [1, 1, 1], [1, 0, 0], [1, 1, 1]], atol=1.0e-10
        )
        np.testing.assert_allclose(w.sum(1), 1)
        self.assertTrue((w >= 0).all())
        np.testing.assert_allclose(np.einsum("ni,nij->nj", w, faces), nearest)

    def test_optical_surface(self):
        v, t, mat = shell([0.01354, 0.01249, 0.0124], n=32)
        a, b, c = v[t].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        self.assertTrue(np.all(np.sum(normal * a, axis=1) > 0.0))
        edges = np.sort(np.stack([t, np.roll(t, -1, axis=1)], -1).reshape(-1, 2), 1)
        pairs, counts = np.unique(edges, axis=0, return_counts=True)
        self.assertTrue(np.all(counts == 2))
        self.assertEqual(len(v) - len(pairs) + len(t), 2)
        self.assertEqual(set(mat), {0, 1, 2})
        with self.assertRaises(ValueError):
            shell([0.01] * 3, pupil=0.006)

    def test_edge_frame(self):
        x = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        R = Rotation.from_rotvec([0.2, -0.54, 0.0])
        v = np.array([[1.0, -2.0, 0.3], [0.0, 1.0, 1.0]])
        np.testing.assert_allclose(
            rotation_edges(v, np.arange(2), x, R.apply(x)), R.apply(v), atol=1.0e-12
        )
        S = support(np.vstack([v, v + 0.01]), 0.05)
        np.testing.assert_allclose(S.toarray(), S.toarray().T)
        np.testing.assert_allclose(S @ np.ones(4), 0, atol=1.0e-12)


class Anatomy(unittest.TestCase):
    def test_mandible_rigid(self):
        tray = np.array(
            [
                [-4.3, -1.0, -15.0],
                [3.1, -0.8, -14.9],
                [19.0, -3.0, -52.1],
                [-20.0, 0.2, -53.8],
            ]
        )
        for t in (0.0, 0.11, 0.4, 0.7, 1.0):
            for lateral in (-0.6, 0.6):
                posed = lower_motion(tray, t, lateral, 0.18)
                np.testing.assert_allclose(pdist(posed), pdist(tray), atol=1.0e-10)
        self.assertLess(lower_motion(tray, 1.0)[0, 1], -20.0)

    def test_no_dental_donors(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            fit, parts = arches(directory)
            for name, count in (("Teeth", 28), ("Gingiva", 2)):
                p, q, lo = [parts[name][k] for k in ("p", "q", "low")]
                links = abs(adjacency(q, len(p))[-1])
                n, component = connected_components(links.T @ links)
                self.assertEqual(n, count)
                self.assertFalse(np.ptp(lo[q].astype(float), 1).any())
                self.assertEqual(set(lo), {False, True})
                self.assertTrue(np.isfinite(p).all())
            self.assertEqual(list(directory.iterdir()), [])
            (directory / "mouth-study.png").touch()
            with self.assertRaises(ValueError):
                arches(directory)

    def test_limb_corrective_cannot_change_rigid_points(self):
        v = (
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [1, 0, 0],
                    [1, 1, 0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [1, 0, 1],
                    [1, 1, 1],
                    [0.0, 1.0, 1.0],
                ]
            )
            * 0.01
        )
        q = np.array(
            [
                [0, 3, 2, 1],
                [4, 5, 6, 7],
                [0, 1, 5, 4],
                [1, 2, 6, 5],
                [2, 3, 7, 6],
                [3, 0, 4, 7],
            ]
        )
        rigid = v[:, 1] > 0.005
        change, trace = Frames(v, q, 0.06).target(
            v[0], np.where(rigid, 0.0, 0.63), np.array([0.2, 0.0, 0.1]), rigid
        )
        np.testing.assert_array_equal(change[rigid], 0.0)
        self.assertTrue(np.any(change[~rigid]))
        self.assertEqual(trace[-1], 0)


if __name__ == "__main__":
    unittest.main()
