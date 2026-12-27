"""Street slots, editable shops and the held-out recipe generator. Entirely offline."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from thrum_pipeline.buildings.city import cell, plan, ranges
from thrum_pipeline.buildings.city.research import retail
from thrum_pipeline.receipts import atomic_write_json, sha256_file

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "buildings" / "seven-shops"


class Retail(unittest.TestCase):
    def test_entry_clearance_depends_on_shop_windows(self):
        layout = json.loads((EXAMPLE / "layout.json").read_text())
        style = json.loads((EXAMPLE / "style.json").read_text())
        homes = plan.plans(layout, style, [item["id"] for item in layout["lots"]])
        self.assertEqual(len(homes), 7)
        self.assertEqual(len({h.shop_name for h in homes}), 7)
        self.assertEqual(
            [h.shop_name for h in homes if not h.through_shop], ["Bookshop"]
        )
        self.assertEqual([h.shop_name for h in homes if h.side_lobby], ["Barbershop"])
        for h in homes:
            self.assertEqual(h.mode, "full")
            self.assertEqual(
                h.shop_entry,
                {"Tea room": 0.955, "Bookshop": 0.9}.get(h.shop_name, h.w / 2),
            )
        self.assertEqual(sum(len(h.levels) for h in homes), 25)
        style["lots"][0]["left_corner"] = True
        with self.assertRaisesRegex(ValueError, "party walls"):
            plan.plans(layout, style, ["M01"])

    def test_holdout_recipe_is_balanced_and_deterministic(self):
        for seed, width in retail.SAMPLES:
            a, b = retail.draw(seed, width)
            self.assertEqual((a, b), retail.draw(seed, width))
            items = plan.plans(a, b, [lot["id"] for lot in a["lots"]])
            self.assertEqual(
                {i.lot["shop"] if not i.side_lobby else "Barber" for i in items},
                set(retail.TRADES),
            )
            self.assertEqual(len(items), 7)
            self.assertAlmostEqual(a["length"], sum(i.w for i in items))

    def test_original_batch_has_verifiable_triangle_ownership(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            buf = cell.Buffer()
            buf.doc.update(
                samplers=[],
                images=[],
                textures=[],
                materials=[
                    dict(name="Brick", pbrMetallicRoughness={}),
                    dict(name="Glazing", alphaMode="BLEND", pbrMetallicRoughness={}),
                ],
            )
            lots = []
            for j, key in enumerate(["R1", "R2", "R3"]):
                pos = np.array([[0, 0, 0], [1, 1, 1], [1, 0, 1]], dtype=np.float32) + j
                attrs = dict(
                    POSITION=pos,
                    NORMAL=np.ones((3, 3)),
                    TANGENT=np.ones((3, 4)),
                    TEXCOORD_0=np.ones((3, 2)),
                )
                for k, material in enumerate((0, 1, 0)):
                    buf.mesh(f"{key}.Test{k}", material, attrs, np.array([0, 1, 2]))
                lots.append(dict(id=key, mode="shell", triangles=3))
            meta = buf.save(folder / "street.glb")
            atomic_write_json(
                folder / "street.json", dict(**meta, length=12, lots=lots)
            )
            block = cell.batch(folder)
            out = ranges.scan(folder)
            self.assertEqual(out["block"], block["glb_sha256"])
            self.assertEqual(
                out["slots"]["R2"], {"Block.Brick": [6, 6], "R2.Glazing": [0, 3]}
            )
            # Updating only the manifest cannot hide a reassignment of faces.
            path = folder / "block.glb"
            data = bytearray(path.read_bytes())
            data[-4:] = bytes(4)
            self.assertNotEqual(data, path.read_bytes())
            path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "out of sync"):
                ranges.scan(folder)
            block["glb_sha256"] = sha256_file(path)
            atomic_write_json(folder / "block.json", block)
            with self.assertRaisesRegex(ValueError, "disagree"):
                ranges.scan(folder)
