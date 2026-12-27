"""Public tests for city placement, address edits and incremental HTTP releases."""

from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from thrum_pipeline.buildings.city import (
    delta,
    edit,
    quarter,
    quarter_edit,
    quarter_paths,
    recipe,
    stream,
    walkways,
)
from thrum_pipeline.receipts import atomic_write_json, sha256_file


def templates(count):
    result = {}
    for i in range(count):
        name = f"row-{i}"
        lot = dict(
            lot="M01",
            label=f"Shop {i}",
            offset=0,
            outline=[[0, 0], [42, 0], [42, -18], [0, -18]],
            approaches=dict(shop=[3, 0.65], home=[5, 0.375]),
            asset=f"mesh-{i}",
            storeys=3,
            support=dict(kind="recipe"),
        )
        result[name] = dict(
            far=name + ".far",
            block=name + ".block",
            street=name + ".street",
            lots=[lot],
        )
    return result


class QuarterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_turns_and_returns(self):
        self.assertEqual(
            [quarter.turn(1, 2, i) for i in range(5)],
            [(1, 2), (2, -1), (-1, -2), (-2, 1), (1, 2)],
        )
        kit = templates(36)
        plan = quarter.layout(3, kit)
        index = quarter.index(plan, kit)
        self.assertEqual(len(index), 36)
        self.assertEqual(len({lot["asset"] for lot in index.values()}), 36)
        self.assertEqual(plan["span_m"], 274)
        self.assertEqual(index["Q01.01E/M01"]["approach_xz_m"]["shop"], [62.65, 59])
        self.assertEqual(index["Q01.01W/M01"]["approach_xz_m"]["shop"], [-0.65, 3])
        footprints = [np.asarray(lot["footprint_xz_m"]) for lot in index.values()]
        for a, b in combinations(footprints, 2):
            overlap = np.minimum(a.max(0), b.max(0)) - np.maximum(a.min(0), b.min(0))
            self.assertTrue((overlap <= 0).any())
        selected = list(quarter.selection(plan, 1))
        self.assertEqual(sum(name == "corner" for piece, name in selected), 2)
        self.assertFalse(
            any(name == "corner" for piece, name in quarter.selection(plan, 0))
        )
        self.assertEqual(sum(name.endswith(".block") for piece, name in selected), 1)
        for size in (0, -1, 21, True):
            with self.assertRaises(ValueError):
                quarter.layout(size, kit)
        with self.assertRaises(ValueError):
            quarter.layout(3, templates(3))

    def test_library_reuse_sorted_by_distance(self):
        kit = templates(10)
        plan = quarter.layout(7, kit)
        self.assertEqual(plan, quarter.layout(7, kit))
        self.assertNotEqual(plan, quarter.layout(7, kit, seed=1))
        positions = defaultdict(list)
        blocks = defaultdict(set)
        for row in plan["rows"]:
            key = row["template"]
            blocks[row["id"][:-1]].add(key)
            positions[key].append(quarter.place(row, 21, 0))
        self.assertEqual(set(map(len, blocks.values())), {4})
        self.assertEqual(Counter(map(len, positions.values())), {19: 4, 20: 6})
        self.assertGreater(
            min(
                math.dist(a, b)
                for items in positions.values()
                for a, b in combinations(items, 2)
            ),
            60,
        )

    def test_crossings_and_obstructions(self):
        kit = templates(10)
        plan = quarter.layout(3, kit)
        proofs = {
            k: dict(strip=0.9, entries={"M01.home": 0.375, "M01.shop": 0.6})
            for k in kit
        }
        lots = quarter.index(plan, kit)
        nodes, edges = quarter_paths.stitch(plan, lots, proofs, 0.85)
        self.assertEqual(sum(e["kind"] == "crossing" for e in edges), 24)
        self.assertEqual(sum(e["kind"] == "approach" for e in edges), 72)
        net = dict(passed=True, nodes=nodes, edges=edges)
        path = walkways.route(net, "Q01.01W/M01.shop", "Q03.03E/M01.home")
        self.assertGreater(path["metres"], 300)
        self.assertIn("bend.", str(path["nodes"]))
        proofs["row-2"]["entries"]["M01.home"] = 0.25
        with self.assertRaisesRegex(ValueError, "Invalid walking"):
            quarter_paths.stitch(plan, lots, proofs, 0.85)
        distances = np.ones((100, 2048), dtype=np.float32)
        x, z = walkways.coords(4, 1)
        distances[z, x] = 0
        self.assertEqual(quarter_paths.check_segment(distances, (10, 1), (2, 1)), 0)
        for end in [(9, 2), (2, 340)]:
            with self.assertRaises(ValueError):
                quarter_paths.check_segment(distances, (2, 1), end)

    def test_edit_isolated_per_placement_and_verified_before_output(self):
        folder = self.root / "row"
        layout, style = recipe.recipe(seed=557)
        atomic_write_json(folder / "layout.json", layout)
        atomic_write_json(folder / "style.json", style)
        mesh = folder / "street.glb"
        mesh.write_bytes(b"geometry")
        digest = sha256_file(mesh)
        atomic_write_json(
            folder / "street.json",
            dict(
                glb_sha256=digest,
                survey=sha256_file(folder / "layout.json"),
                art_direction=sha256_file(folder / "style.json"),
            ),
        )
        kit = {"A": {"street": "A.street"}}
        plan = dict(
            paths={"A.street": "row/street.glb"},
            digests={"A.street": digest},
            rows=[dict(id=k, template="A") for k in ("east", "west")],
        )
        atomic_write_json(self.root / "plan.json", plan)
        atomic_write_json(self.root / "templates.json", kit)
        first = quarter_edit.inventory(self.root)
        request = dict(
            base=first["base"],
            edits=[dict(address="west/M01", set=dict(label="Green House"))],
        )
        stamp, entries = quarter_edit.recipes(self.root)
        self.assertEqual(edit.change(stamp, entries, request), ["west"])
        self.assertEqual(entries["west"][1]["lots"][0]["label"], "Green House")
        self.assertEqual(entries["east"][1], style)
        self.assertEqual(first, quarter_edit.inventory(self.root))
        out = self.root / "forbidden"
        with self.assertRaisesRegex(ValueError, "base revision"):
            quarter_edit.edition(self.root, dict(request, base="expired"), out)
        self.assertFalse(out.exists())
        quarter_edit.verify(plan, {"A.street": mesh})
        mesh.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Modified source"):
            quarter_edit.verify(plan, {"A.street": mesh})
        atomic_write_json(folder / "style.json", {})
        with self.assertRaisesRegex(ValueError, "modified source"):
            quarter_edit.inventory(self.root)

    def test_other_lots_must_match(self):
        kit = templates(4)
        plan = quarter.layout(2, kit)
        before = quarter.index(plan, kit)
        after = deepcopy(before)
        target, sibling = tuple(before)[:2]
        after[target].update(asset="new", label="New trade", source="changed")
        after[sibling].update(source="changed")
        self.assertEqual(quarter_edit.confirm(before, after, [target]), [target])
        with self.assertRaises(ValueError):
            quarter_edit.confirm(before, after, [sibling])
        after[target]["origin_xz_m"][0] += 0.01
        with self.assertRaisesRegex(ValueError, "Unexpected change"):
            quarter_edit.confirm(before, after, [target])

    def test_deploy_shared_resource_and_check_integrity(self):
        base, edition, patch, out = (self.root / k for k in ("a", "b", "patch", "out"))
        for target in base, edition:
            library = stream.Library(target)
            shared = library.store(b"common", "bin")
            change = library.store(target.name.encode(), "jpg")
            atomic_write_json(target / "world.json", dict(files=library.files))
            (target / "index.html").write_text(target.name)
        summary = delta.create(base, edition, patch)
        self.assertEqual(summary["added"], [change])
        self.assertEqual(summary["inherited"], 1)
        self.assertFalse((patch / shared).exists())
        delta.apply(base, patch, out)
        self.assertEqual(
            {p.name: p.read_bytes() for p in edition.iterdir()},
            {p.name: p.read_bytes() for p in out.iterdir()},
        )
        with self.assertRaisesRegex(ValueError, "Wrong baseline"):
            delta.apply(edition, patch, self.root / "wrong")
        (patch / change).write_bytes(b"X")
        with self.assertRaisesRegex(ValueError, "Stale resource"):
            delta.apply(base, patch, self.root / "bad")
        self.assertFalse((self.root / "bad").exists())
        with self.assertRaisesRegex(ValueError, "resource name"):
            delta.checked(base, "../index.html", {})
