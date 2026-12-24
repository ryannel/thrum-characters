"""Known translations, reciprocal failures and pinhole pairs."""

import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "pipeline"))
from harness.stage import Lens
from inspection.dense_match import (
    Field,
    tracks,
    grid_xy,
    pixels,
    sample,
    epipolar,
    fundamental,
)


def flow(dx=0.0, scale=1.0, step=2):
    shape = 16, 22
    x = grid_xy(tuple(i // step for i in shape))
    m = (x * step + step // 2 + 0.5) / np.array(shape[::-1]) * 2 - 1
    m[:, 0] = m[:, 0] * scale + dx
    return Field(
        step,
        shape,
        m.reshape(16 // step, 22 // step, 2),
        np.ones((16 // step, 22 // step)),
    )


class Match(unittest.TestCase):
    def test_pixel_centers_and_strides(self):
        for r in [1, 2]:
            f = flow(step=r)
            xy = pixels(f.grid(), np.array(f.shape[::-1]))
            np.testing.assert_allclose(
                xy, grid_xy(f.weight.shape) * r + r // 2, atol=1.0e-10
            )
            m = tracks(f, f, [22, 16], [22, 16])
            np.testing.assert_allclose(m.stretch, 1.0)
            np.testing.assert_allclose(m.p, m.q)
            self.assertTrue(m.keep().all())

    def test_mutual_translation_and_flip(self):
        step = 4 / 22
        a, b = flow(step), flow(-step)
        rows = tracks(a, b, [22, 16], [22, 16])
        use = rows.keep(cycle=0.01)
        self.assertEqual(use.sum(), 80)
        np.testing.assert_allclose(rows.q[use, 0] - rows.p[use, 0], 2.0)
        self.assertFalse(tracks(a, a, [22, 16], [22, 16]).keep().any())
        mirror = flow(scale=-1.0)
        self.assertFalse(tracks(mirror, mirror, [22, 16], [22, 16]).keep().any())
        small = rows.subset(rows.sparse(use, cell=7))
        for p in (small.p, small.q):
            self.assertEqual(len(np.unique(np.floor(p / 7), axis=0)), len(p))

    def test_invalid_depth_and_grid(self):
        with self.assertRaises(ValueError):
            Field(0, (6, 6), np.zeros((2, 2, 2)), np.zeros((2, 2)))
        result = sample(
            np.arange(16).reshape(4, 4),
            np.array([[0.5, 1.0], [np.nan, 1.0], [3.1, 2.0]]),
        )
        self.assertAlmostEqual(result[0], 4.5)
        z = sample(np.zeros((3, 4), dtype="B"), np.array([[2, 2], [4, 2]]))
        self.assertEqual(z[0], 0.0)
        self.assertTrue(np.isnan(z[1]))
        self.assertTrue(np.isnan(result[1:]).all())

    def test_rigid_incidence(self):
        rng = np.random.default_rng(42)
        points = rng.uniform(-50, 50, (150, 3))

        def lens(yaw):
            return Lens(
                np.array([2048, 2560]),
                Rotation.from_euler("yx", [yaw, 0.09]).as_matrix(),
                np.array([12 * yaw, 5.0, 3.0]),
                5.1 + yaw,
                np.array([1023.0, 895.0 + yaw]),
                0.00083,
            )

        a, b = lens(-0.26), lens(1.02)
        p, q = [c.project(points)[:, :2] for c in (a, b)]
        F = fundamental(a, b)
        np.testing.assert_allclose(epipolar(F, p, q), 0.0, atol=1.0e-8)
        line = np.c_[p, np.ones(len(p))] @ F.T
        dx = line[:, :2] / np.linalg.norm(line[:, :2], axis=1, keepdims=True)
        np.testing.assert_allclose(epipolar(F, p, q - 12 * dx), -12.0, atol=1.0e-8)
        with self.assertRaises(ValueError):
            fundamental(a, a)


class CompressedArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = sys.path[:]
        cls.addClassCleanup(lambda: sys.path.__setitem__(slice(None), old))
        for sub in ("100-cast", "102-bearings"):
            sys.path.insert(0, str(root / "proof" / sub))
        import correspond, matcher102

        cls.study = correspond
        cls.matcher = matcher102

    def test_flip_vectors_and_covectors(self):
        n = 8
        rng = np.random.default_rng(954)
        d = {}
        for s in ["AB", "BA"]:
            d["warp_" + s] = rng.uniform(-1, 1, (n, n, 2))
            d["overlap_" + s] = rng.uniform(0, 1, (n, n, 1))
            d["precision_" + s] = rng.normal(size=(n, n, 2, 2))
        flip = self.study.unreflect(d)
        # Reversing the picture negates x and the mixed precision entries.
        np.testing.assert_array_equal(
            flip["warp_BA"][1, -1], d["warp_BA"][1, 0] * [-1, 1]
        )
        np.testing.assert_array_equal(
            flip["precision_AB"][1, -1], d["precision_AB"][1, 0] * [[1, -1], [-1, 1]]
        )
        for name, value in self.study.unreflect(flip).items():
            np.testing.assert_array_equal(value, d[name])
        output = self.study.pack(flip, 2)
        f = Field.load(output, "AB")
        np.testing.assert_allclose(f.warp, flip["warp_AB"][1::2, 1::2])
        with self.assertRaises(ValueError):
            self.study.pack(d, 0)
        with self.assertRaises(ValueError):
            self.study.unreflect(dict(unknown=np.zeros((1, 1))))

    def test_holdout_rejected_before_io(self):
        with self.assertRaisesRegex(ValueError, "Reserved smile"):
            self.study.sources("smile", extra=True)

    def test_striped_against_native_if_present(self):
        # The published code is an optional local dependency. No network or weights.
        import importlib.util

        fn = (
            self.study.CONFIG
            / ("RoMaV2-" + self.matcher.ROMA)
            / "src/romav2/local_correlation.py"
        )
        if not fn.is_file() or importlib.util.find_spec("torch") is None:
            self.skipTest("Need the cached correlation source and torch")
        from zipfile import ZipFile

        archive = self.study.CONFIG / "roma.zip"
        self.assertEqual(self.matcher.sha(archive), self.matcher.ASSETS["roma.zip"])
        with ZipFile(archive) as z:
            self.assertEqual(
                fn.read_bytes(), z.read(str(fn.relative_to(self.study.CONFIG)))
            )
        spec = importlib.util.spec_from_file_location("local102", fn)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        import torch

        rng = torch.Generator().manual_seed(483)
        b, k, c, r, h, w = 2, 9, 7, 1, 29, 25
        args = (
            *(torch.rand(b, c, h, w, generator=rng) for i in range(2)),
            torch.rand(b, h, w, 2, generator=rng) * 2 - 1,
            torch.randn(1, k, 2, generator=rng) * 0.2,
            b,
            k,
            c,
            r,
            h,
            w,
            "cpu",
        )
        full = mod.native_torch_local_corr
        for sampling in ("bilinear", "nearest"):
            torch.testing.assert_close(
                full(*args, sample_mode=sampling),
                self.matcher.stripe(full)(*args, sample_mode=sampling),
            )
