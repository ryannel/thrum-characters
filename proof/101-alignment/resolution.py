"""Audit authored and fixed triangles at every resolution of a reopened facial rig."""

import argparse
from pathlib import Path
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from target import HOME, SUBJECT, read, digest
from cache100 import valid, ROOT
from archive101 import CACHE
from perform import setup
from inspect_master import bpy
from conform import islands, LID, mirror
from multires import array
from master import AXES
from inspection.contacts import Contacts, sites, by_type, lineage
from inspection.records import Record, contract, signature
from inspection.regions import head_regions
from inspection.plane import Plane
from inspection.projection import draw
from harness.stage import Lens
from plates import label, clay, BG, INK, AMBER, MUTED, MINT

SOURCE = "Contact ancestry"
OBJECTS = ("Master", "EyeLeft", "EyeRight", "Tongue", "Teeth")
ID = {
    "Clay": 0,
    "Globe": 1,
    "Iris relief": 2,
    "Pupil relief": 3,
    "Teeth": 4,
    "Tongue": 5,
    "Gingiva": 6,
}


def parents(body, count):
    mesh = body.data
    if SOURCE in mesh.attributes or len(mesh.polygons) != count:
        raise ValueError("Check skin correspondence")
    a = mesh.attributes.new(SOURCE, "INT", "FACE")
    a.data.foreach_set("value", 1 + np.arange(count, dtype=np.int32))
    mesh.update()


def map_parent(mesh, q, level):
    a = mesh.attributes[SOURCE]
    if a.domain != "FACE" or a.data_type != "INT":
        raise ValueError("Lost inspection attribute")
    tag = np.empty(len(mesh.polygons), np.int32)
    a.data.foreach_get("value", tag)
    who = np.empty(len(mesh.loop_triangles), np.int32)
    mesh.loop_triangles.foreach_get("polygon_index", who)
    return lineage(tag - 1, who, len(q), level)


def regions(q, isl, p, anchor):
    eyes = np.array([p[i].mean(0) for i in [mirror()[LID], LID]])
    zones = head_regions(p[q].mean(1), np.ones(len(q), bool), anchor, eyes)
    out = np.asarray(["other", *zones.names], dtype="<U32")[zones.ids]
    x = p[q, 0].mean(1) - anchor[0]
    out[isl == 1] = np.where(x[isl == 1] >= 0, "lining.L", "lining.R")
    return out


class Evaluator:
    """Track stable parent IDs through the modifier stack without saving them."""

    def __init__(self, master):
        path = HOME / valid(master)
        self.master = master
        self.sha = digest(path / SUBJECT.blend)
        self.recipe = read(path / "recipes.json")
        self.base = HOME / valid(self.recipe["options"]["src"]) / "basis.npz"
        with np.load(self.base) as b:
            p = b["limit"]
            self.seam = p[[474, 493]].mean(0)
            self.center = self.seam - [0.0, float(b["ground"]), 0.0]
            self.q, _, isl = islands()
            if not np.array_equal(self.q, b["q"]):
                raise ValueError("Wrong artist cage")
            self.zones = regions(self.q, isl, p, self.seam)
        self.keys, self.rig, _, _, _ = setup(path, 0)
        self.body = bpy.data.objects["Master"]
        parents(self.body, len(self.q))
        self.tree = None
        self.mod = self.body.modifiers["Sculpt detail"]
        if self.mod.type != "MULTIRES":
            raise ValueError("Missing surface")
        self.states = {k: r["controls"] for k, r in self.recipe["actions"].items()}
        self.states["rest"] = {}
        self.codes = set(self.keys.keys())
        self.mapping = {}

    def close(self):
        if self.tree is not None:
            self.tree.close()
            self.tree = None

    def select(self, level):
        self.close()
        if not 0 <= level <= self.mod.total_levels:
            raise ValueError("Unsupported resolution")
        self.level = level
        self.mod.levels = level
        self.mapping = {}
        self.neutral, self.tri, self.part, self.parent = self.frame({}, initial=True)
        self.tree = Contacts(self.neutral, self.tri)

    def frame(self, controls, initial=False):
        if not set(controls).issubset(self.codes):
            raise ValueError("Unknown action")
        for key in self.keys[1:]:
            if not key.name.startswith("Corrective "):
                key.value = float(controls.get(key.name, 0.0))
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        offset = 0
        points = []
        triangles = []
        labels = []
        roots = []
        for name in OBJECTS:
            obj = bpy.data.objects[name].evaluated_get(graph)
            mesh = obj.data
            mat = np.array(obj.matrix_world)
            v = (array(mesh) @ mat[:3, :3].T + mat[:3, 3]) @ AXES * 1.0e3 - self.center
            mesh.calc_loop_triangles()
            t = np.empty((len(mesh.loop_triangles), 3), np.int32)
            mesh.loop_triangles.foreach_get("vertices", t.ravel())
            if initial:
                # The head selection always uses the same neutral geometry.
                # Keep whole parent quads at the boundary, on every level.
                if name == "Master":
                    pa = map_parent(mesh, self.q, self.level)
                    allowed = np.unique(pa[(v[:, 1] > -101.0)[t].any(1)])
                    use = np.isin(pa, allowed)
                    roots.append(pa[use])
                else:
                    use = slice(None)
                    roots.append(np.full(len(t), -1, dtype=np.int32))
                ix = np.unique(t[use])
                inv = np.full(len(v), -1, np.int32)
                inv[ix] = np.arange(len(ix), dtype=np.int32)
                self.mapping[name] = (ix, inv, use, len(t))
            ix, inv, use, n = self.mapping[name]
            if n != len(t) or len(inv) != len(v):
                raise ValueError("Changed topology")
            face = inv[t[use]]
            if face.min() < 0:
                raise ValueError("Lost neutral partition")
            points.append(v[ix])
            triangles.append(face + offset)
            if name == "Master":
                labels.append(np.zeros(len(face), dtype=np.uint8))
            else:
                ids = np.empty(len(t), np.int32)
                mesh.loop_triangles.foreach_get("material_index", ids)
                labels.append(
                    np.asarray([ID[m.name] for m in mesh.materials], np.uint8)[ids]
                )
            offset += len(ix)
        p = np.vstack(points)
        t = np.vstack(triangles)
        r = np.concatenate(labels)
        if initial:
            return p, t, r, np.concatenate(roots)
        if not np.array_equal(r, self.part):
            raise ValueError("Lost material order")
        return p, t

    def evaluate(self, state, *, previous=None, ablate=False):
        p, t = self.frame(state)
        fixed = self.tree.pairs(p)
        changes = int(np.count_nonzero((t != self.tri).any(1)))
        if changes:
            with Contacts(p, t) as live:
                dynamic = live.pairs(p)
        else:
            dynamic = fixed
        traces = {}
        for name, pairs, idx in [("fixed", fixed, self.tri), ("live", dynamic, t)]:
            found, hits, ignored = sites(
                self.parent, idx, self.part, self.neutral, p, pairs, self.zones
            )
            traces[name] = dict(
                count=len(hits),
                ignored=ignored,
                sites=found,
                types=by_type(self.part, hits),
            )
        if previous is not None:
            track = self.tree.pairs(previous, p)
            found, hits, ignored = sites(
                self.parent, self.tri, self.part, self.neutral, p, track, self.zones
            )
            traces["interval"] = dict(
                count=len(hits),
                ignored=ignored,
                sites=found,
                types=by_type(self.part, hits),
            )
        details = dict(paths=traces, triangles=len(t), diagonal_changes=changes)
        if ablate and any(x["count"] for x in traces.values()):
            details["without"] = {}
            disabled = []
            try:
                for m in list(self.body.modifiers)[::-1]:
                    if m.type != "NODES" or not m.show_viewport:
                        continue
                    disabled.append(m)
                    m.show_viewport = False
                    evidence, _, _ = self.evaluate(state)
                    counts = {k: r["count"] for k, r in evidence["paths"].items()}
                    details["without"][m.name] = dict(
                        muted=[v.name for v in disabled], counts=counts
                    )
                    if max(counts.values()) == 0:
                        break
            finally:
                for m in disabled:
                    m.show_viewport = True
                bpy.context.view_layer.update()
        return details, p, t


def add_rows(book, case, level, stats, regions):
    for mode, data in stats["paths"].items():
        name = f"{mode}{level}"
        grouped = {"all": data["count"]}
        for region in regions:
            grouped[region] = 0
        for site in data["sites"].values():
            for zone in set(site["regions"]):
                grouped[zone] = grouped.get(zone, 0) + site["pairs"]
        for zone, count in grouped.items():
            raw = [
                s
                for s in data["sites"].values()
                if zone == "all" or zone in s["regions"]
            ]
            book.add(
                case,
                zone,
                name,
                "failed" if count else "close",
                "pairs",
                error=count,
                details=dict(
                    diagonals=stats["diagonal_changes"],
                    ignored=data["ignored"],
                    types=data["types"],
                    sites=raw[:12],
                    ablation=stats.get("without", {}),
                ),
            )


def portrait(v, t, r):
    size = (480, 590)
    anchor = np.array([0.0, 41.0, 0.0])
    cam = Lens(np.array(size), np.eye(3), anchor, 2.4, (np.array(size) - 1) * 0.5, 0.0)
    view = Plane(cam.center, 1 / 2.4, size, 1 / 2.4)
    colors = np.uint8([1, 2, 3, 4, 5, 7, 8])[r]
    return clay(draw(cam, view, v, t, colors), view.step), cam


def summary(master, action, states, frames, level, dest):
    """Report each resolution separately. Show even the hidden locations."""
    w = 1004
    h = 59 + 620 + 109 + 40 * len(states)
    im = Image.new("RGB", (w, h), BG)
    dr = ImageDraw.Draw(im)
    label(
        dr,
        (16, 10),
        f"{SUBJECT.stem}    /    {action}     ·     Skin contact",
        26,
        INK,
        True,
    )
    label(dr, (w - 267, 16), master + "    ·    L" + str(level) + " preview", 17, MUTED)
    for i, ((img, cam), pose) in enumerate(zip(frames, ["neutral_mm", "posed_mm"])):
        dx = 12 + 500 * i
        label(
            dr, (dx + 3, 57), ["Neutral location", "Moving surface"][i], 18, INK, True
        )
        im.paste(img, (dx, 84))
        for st in states.values():
            for kind, trace in st["paths"].items():
                for site in trace["sites"].values():
                    loc = cam.project(np.array(site[pose]))[:, :2]
                    for x, y in loc:
                        x += dx
                        y += 84
                        radius = 7 if kind == "fixed" else 4
                        dr.ellipse(
                            (x - radius, y - radius, x + radius, y + radius),
                            outline=AMBER if kind == "fixed" else (227, 98, 109),
                            width=2,
                        )
    label(
        dr,
        (16, 685),
        "Orange    fixed triangles        Red    live triangles       Positions include hidden patches.",
        17,
        MUTED,
    )
    for x, s in [
        (16, "Level"),
        (126, "Fixed"),
        (245, "Live"),
        (375, "Changed diagonals*"),
        (602, "Contact regions"),
    ]:
        label(dr, (x, 723), s, 17, INK, True)
    for n, (level, st) in enumerate(states.items()):
        y = 756 + 40 * n
        bad = set()
        label(dr, (16, y), "L" + str(level), 17, INK)
        for key, x in [("fixed", 126), ("live", 245)]:
            data = st["paths"][key]
            label(
                dr,
                (x, y),
                str(data["count"]),
                18,
                (239, 136, 135) if data["count"] else MINT,
                True,
            )
            for s in data["sites"].values():
                bad.update(s["regions"])
        label(dr, (378, y), str(st["diagonal_changes"]), 17, INK)
        label(
            dr,
            (602, y),
            ", ".join(sorted(bad)[:4]) or "No crossings detected",
            17,
            AMBER if bad else MUTED,
        )
    label(
        dr,
        (16, h - 28),
        "* Triangle records changed since neutral. Counts exclude shared vertices and expected eye and gum contacts.",
        15,
        MUTED,
    )
    im.save(dest, quality=95, subsampling=0)


def run(master, label_name, actions, levels=None, ablate=False, gate=False):
    start = monotonic()
    out = CACHE / valid(label_name)
    out.mkdir(exist_ok=False)
    x = Evaluator(master)
    rules = contract(
        [
            Path(__file__),
            ROOT / "pipeline/inspection/contacts.py",
            ROOT / "pipeline/inspection/regions.py",
            ROOT / "pipeline/swept.cpp",
        ]
    )
    book = Record(SUBJECT.stem, master, x.sha, "local", "clearance", rules)
    if levels is None:
        levels = list(range(x.mod.total_levels + 1))
    if len(set(levels)) != len(levels) or not levels or not actions:
        raise ValueError("Check sequence")
    levels = sorted(levels)
    preview = min(levels, key=lambda i: abs(i - 2))
    cases = {}
    table = {}
    images = {}
    scope = sorted(
        set(x.zones.tolist())
        | {"teeth", "gingiva", "sclera", "iris", "pupil", "tongue"}
    )
    for k in actions:
        if k not in x.states:
            raise ValueError("Unknown pose " + k)
        cases[k] = book.case(
            k,
            "head",
            dict(action=k, basis=digest(x.base), levels=levels, ablate=ablate),
            recipe=signature(x.states[k]),
            plate=k + ".jpg",
        )
        table[k] = {}
    failures = 0
    for l in levels:
        x.select(l)
        if l == preview:
            neutral = portrait(x.neutral, x.tri, x.part)
        for k in actions:
            info, p, t = x.evaluate(x.states[k], ablate=ablate)
            if l == preview:
                images[k] = [neutral, portrait(p, t, x.part)]
            table[k][l] = info
            add_rows(book, cases[k], l, info, scope)
            counts = {key: item["count"] for key, item in info["paths"].items()}
            failures += int(max(counts.values()) > 0)
            print(
                l,
                k,
                counts,
                info["diagonal_changes"],
                round(monotonic() - start, 2),
                flush=True,
            )
    x.close()
    for k in actions:
        summary(master, k, table[k], images[k], preview, out / (k + ".jpg"))
    elapsed = round(monotonic() - start, 2)
    book.save(out, levels=levels, seconds=elapsed, failed=failures, trace=table)
    print(
        master,
        elapsed,
        "failed",
        failures,
        "of",
        len(actions) * len(levels),
        flush=True,
    )
    if gate and failures:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label_name")
    cli.add_argument("--actions", nargs="+", default=["rest", "smile", "aa"])
    cli.add_argument("--levels", nargs="+", type=int)
    cli.add_argument("--ablate", action="store_true")
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
