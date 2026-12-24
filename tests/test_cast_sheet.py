"""An original source per sheet role. All sensors see the same measured pixels."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proof/100-cast"))
from character100 import CHOICE, complete, sheet, compose, sheet_prompt, BASE
from one100 import PROMPT, text, sweep, SEEDS


class Sheet(unittest.TestCase):
    def test_seed_only(self):
        self.assertEqual(text("turn"), PROMPT)
        with patch("one100.plan", side_effect=lambda k, m, g, p, s: g):
            graphs = sweep()
        sample = []
        for g in graphs:
            sample.append(g["sampler"]["inputs"].pop("seed"))
            self.assertTrue(PROMPT in g["positive"]["inputs"]["text"])
            self.assertFalse(any(n["class_type"] == "LoadImage" for n in g.values()))
        self.assertEqual(sample, list(SEEDS))
        self.assertTrue(all(g == graphs[0] for g in graphs))

    def test_sheet(self):
        g = complete()
        self.assertEqual(
            len([v for v in g.values() if v["class_type"] == "ImageStitch"]), 4
        )
        self.assertEqual(
            {
                n["inputs"]["image"]
                for n in g.values()
                if n["class_type"] == "LoadImage"
            },
            {k + ".png" for k in CHOICE},
        )
        ports = g["condition"]["inputs"]
        self.assertEqual(
            [ports[f"images.image_{i}"] for i in range(3)],
            [["sheet", 0], ["scalp", 0], ["turn", 0]],
        )
        self.assertEqual(g["front"]["inputs"]["image"], ["decode", 0])
        self.assertEqual(g["fields"]["inputs"]["front"], ["front", 1])
        self.assertEqual(g["crop"]["inputs"]["images"], ["front", 0])
        self.assertEqual(g["foreground"]["inputs"]["image"], ["front", 0])
        self.assertEqual(ports["vae"], g["decode"]["inputs"]["vae"])
        self.assertNotEqual(ports["vae"], g["mesh"]["inputs"]["vae"])
        for n in g.values():
            for value in n["inputs"].values():
                if isinstance(value, list):
                    self.assertIn(value[0], g)

    def test_fail_incomplete(self):
        with self.assertRaises(ValueError):
            sheet(CHOICE[:-1] + (CHOICE[0],))
        with self.assertRaises(ValueError):
            compose(sheet_prompt(), sheet(), ["unknown"], BASE, 1)
        with self.assertRaises(ValueError):
            compose("bad", sheet(), ["scalp"], BASE, 1)

    def test_surface_does_not_change_with_colour(self):
        from take100 import calibrate

        y, x = np.mgrid[-1:1:384j, -0.67:0.67:256j]
        fg = (abs(y) < 0.88) & (abs(x) < 0.31)
        rgb = np.full((*x.shape, 3), 238, "u1")
        rgb[fg] = [190, 147, 111]
        # Smooth sloped surface with a narrow relief feature under a flat colour.
        z = (
            2.1
            + x * x * 0.25
            + y * y * 0.08
            - 0.004 * np.exp(-((x / 0.023) ** 2 + (y / 0.034) ** 2))
        )
        points = np.stack((x, y, z), axis=-1).astype("f")
        dy, dx = np.gradient(z, 2 / 383, 1.34 / 255)
        n = np.stack((dx, -dy, np.ones_like(z)), axis=-1).astype("f")
        n[~fg] = [0, 0, -1]
        a, _ = calibrate(rgb, n, points, 1.71)
        rgb[fg & (abs(y) < 0.13)] = [8, 30, 155]
        b, _ = calibrate(rgb, n, points, 1.71)
        for k in ("normal", "depth", "valid"):
            np.testing.assert_array_equal(a[k], b[k])
        self.assertFalse(b["exclude"].any() or b["coverage"].any())
        self.assertGreater(b["depth"][192, 128] - b["depth"][187, 128], 0.001)

    def test_strict_side_and_front_camera_bounds(self):
        from tempfile import TemporaryDirectory
        from PIL import Image
        from coverage100 import guide

        with TemporaryDirectory() as tmp:
            for name in ("left", "right", "front", "rear", "high", "low"):
                path = Path(tmp) / (name + ".png")
                guide(name, path)
                with Image.open(path) as output:
                    self.assertEqual(output.size, (1024, 1536))
                    y, x = np.where(np.asarray(output)[:, :, 0] < 210)
                    self.assertGreater(
                        min(y.min(), x.min(), 1535 - y.max(), 1023 - x.max()), 10
                    )
                    self.assertGreater(np.ptp(y), 1000)

    def test_early_shape_requires_same_framing_chain_and_keeps_lock(self):
        from tempfile import TemporaryDirectory
        from cache100 import digest, write
        from earlyvolume import reuse_steps, STAGES, SEED

        with TemporaryDirectory() as tmp:
            src, dst = [Path(tmp) / k for k in ("trial", "locked")]
            for d in (src, dst):
                d.mkdir()
                (d / "input.png").write_bytes(b"identical projection")
            write(dst / "input.json", dict(lock="final"))
            prev = digest(src / "input.png")
            for label in STAGES[1:]:
                f = src / (
                    label + "512." + ("npz" if label == "mesh" else "safetensors")
                )
                f.write_bytes(label.encode())
                write(
                    f.with_suffix(".json"),
                    dict(
                        stage=label,
                        seed=SEED,
                        part="body",
                        size=512,
                        input=prev,
                        output=digest(f),
                    ),
                )
                prev = digest(f)
            self.assertEqual(reuse_steps(src, dst, 512), prev)
            self.assertEqual(digest(dst / "mesh512.npz"), prev)
            self.assertIn(b"final", (dst / "input.json").read_bytes())
            (src / "coarse512.safetensors").write_bytes(b"stale")
            with self.assertRaisesRegex(ValueError, "chain"):
                reuse_steps(src, dst, 512)
            (dst / "input.png").write_bytes(b"new lighting")
            with self.assertRaisesRegex(ValueError, "framing"):
                reuse_steps(src, dst, 512)
