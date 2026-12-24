"""Cross-model links, round trip and per-plate reuse. No workers or inference."""

import tempfile
import sys
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proof/100-cast"))
from fields100 import VIEWS, archive, measure, readings
from wire import compile_flow, audit
from schema_check import cases


class Graph(unittest.TestCase):
    def test_scopes(self):
        for name, g in cases():
            with self.subTest(name=name):
                self.assertTrue(audit(g))
                count = len(VIEWS) if name.endswith("_turn") else 1
                self.assertEqual(len(g["fields"]["inputs"]), count)
                h3 = [
                    k
                    for k, v in g.items()
                    if v["class_type"] == "MiniMaxH3ImageConditioning"
                ]
                self.assertEqual(len(h3), 0 if name.startswith("replay") else count)
                self.assertEqual(g["crop"]["inputs"]["images"], ["front", 0])
                self.assertEqual(g["fields"]["inputs"]["front"], ["front", 1])
                self.assertEqual(
                    sum(v["class_type"] == "SaveGLB" for v in g.values()), 1
                )
                self.assertEqual(g["mesh"]["inputs"]["vae"], ["tr_vae", 0])
                if name.startswith("prompts"):
                    self.assertEqual(
                        g["h3_front_condition"]["inputs"]["images.image_0"], ["body", 0]
                    )
                    self.assertEqual(
                        g["h3_front_condition"]["inputs"]["images.image_1"],
                        ["portrait", 0],
                    )
                    self.assertEqual(
                        g["krea_body_decode"]["inputs"]["vae"], ["krea_vae", 0]
                    )

    def test_latent_is_not_interchangeable(self):
        for key, input, replacement in [
            ("h3_front_decode", "vae", ["tr_vae", 0]),
            ("h3_front_condition", "vae", ["krea_vae", 0]),
            ("h3_front_condition", "images.image_0", ["portrait", 0]),
            ("h3_front_sampler", "latent_image", ["krea_body_sampler", 0]),
            ("mesh", "vae", ["h3_vae", 0]),
            ("crop", "images", ["h3_front_decode", 0]),
            ("fields", "front", ["profile", 1]),
            ("krea_body_decode", "vae", ["h3_vae", 0]),
            ("h3_front_decode", "samples", ["h3_front_sampler", 1]),
        ]:
            g = compile_flow("prompts")
            g[key]["inputs"][input] = replacement
            with self.assertRaises(ValueError):
                audit(g)


class Adapter(unittest.TestCase):
    def setUp(self):
        import torch

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sample = torch.linspace(0, 1, 96 * 64 * 3).reshape(1, 96, 64, 3)

    def test_canonical(self):
        data, plate = archive(self.sample, "front", self.root, {})
        with Image.open(plate.root / "image.png") as original:
            np.testing.assert_array_equal(np.array(original), np.array(plate.rgb))
        np.testing.assert_array_equal(np.array(plate.rgb), data[0].numpy() * 255)
        _, again = archive(self.sample, "front", self.root, {})
        self.assertEqual(again.digest, plate.digest)
        for bad in (
            self.sample[0],
            self.sample[:, :, :50],
            self.sample.repeat(2, 1, 1, 1),
            self.sample[..., :2],
            self.sample * float("nan"),
        ):
            with self.assertRaises(ValueError):
                archive(bad, "front", self.root, {})

    def test_motion_fields(self):
        def sensor(im, shape):
            self.assertEqual(im.size, (1364, 2046))
            self.assertEqual(shape, (1023, 682))
            return np.array([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]])

        _, plate = archive(self.sample, "front", self.root, {})
        for task in ("normal", "pointmap", "pose"):
            a, regions = readings(task, "motion", plate.rgb, self.root, sensor)
            self.assertEqual(set(regions), {"full"})
            if task == "pose":
                self.assertEqual(set(a), {"pose"})
            else:
                np.testing.assert_array_equal(
                    a[task + "_flip"], [[[-4.0, 5.0, 6.0], [-1.0, 2.0, 3.0]]]
                )

    def test_measure(self):
        inc = []
        plates = [
            archive(im, v, self.root, {})[1]
            for im, v in ((self.sample, "front"), (1 - self.sample, "left"))
        ]

        def loader(name):
            inc.append(name)

            def observe(im, size):
                if name == "pose":
                    return np.ones((63, 3), dtype="f") * 0.5
                return np.full((2, 3, 3), 0.25 if name == "normal" else 1.5, dtype="f")

            return observe

        measure("whole", plates, loader)
        measure("whole", plates, loader)
        self.assertEqual(inc, ["pose", "normal", "pointmap"])
        base = plates[0].root / "whole"
        with np.load(base / "pointmap.npz") as points:
            self.assertIn("pointmap_other", points)
            self.assertIn("pointmap_footB", points)
            self.assertIn("pointmap_kneeA", points)
            self.assertIn("pointmap_knees", points)
            self.assertEqual(len(points.files), 10)
        with np.load(base / "normal.npz") as normal:
            self.assertTrue(np.all(normal["normal_head"] == 0.25))
        (base / "normal.npz").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            measure("whole", plates, loader)

    def test_probe_multiple_roles(self):
        from fields100 import parse_sources, sha

        for key in ["angle", "head"]:
            (self.root / key).mkdir()
            (self.root / key / "image.png").write_bytes(key.encode())
        a = sha(self.root / "angle/image.png")
        b = sha(self.root / "head/image.png")
        (self.root / "angle/digest").write_text(a)
        modes, plates = parse_sources(
            "whole", ["angle@" + a, "head@" + b + ":portrait"], self.root
        )
        self.assertEqual(modes, {"angle": "whole", "head": "portrait"})
        self.assertEqual([p.digest for p in plates], [a, b])
        for bad in (
            ["angle", "angle"],
            ["head"],
            ["head@" + a],
            ["angle@" + b],
            ["angle:bogus"],
            ["../raw"],
            [],
        ):
            with self.assertRaises(ValueError):
                parse_sources("whole", bad, self.root)

    def test_batch_kinds(self):
        plates = [
            archive(im, v, self.root, {})[1]
            for im, v in ((self.sample, "front"), (1 - self.sample, "portrait"))
        ]
        modes = {p.root.name: k for p, k in zip(plates, ["quick", "portrait"])}
        loads = []

        def loader(k):
            loads.append(k)
            return lambda image, size: (
                np.ones((63, 3), "f") * 0.5 if k == "pose" else np.zeros((2, 3, 3), "f")
            )

        measure(modes, plates, loader)
        measure(modes, plates, loader)
        self.assertEqual(loads, ["pose", "normal", "pointmap"])
        self.assertFalse((plates[1].root / "portrait/pose.npz").exists())
        with np.load(plates[0].root / "quick/normal.npz") as data:
            self.assertEqual(set(data.files), {"normal", "normal_head", "normal_crop"})
        with np.load(plates[1].root / "portrait/normal.npz") as data:
            self.assertEqual(set(data.files), {"normal", "normal_flip"})

    def test_mirror(self):
        im = Image.new("RGB", (16, 24))
        a, _ = readings(
            "normal", "portrait", im, self.root, lambda i, size: np.ones((2, 3, 3), "f")
        )
        np.testing.assert_array_equal(a["normal_flip"][0, 0], [-1, 1, 1])
