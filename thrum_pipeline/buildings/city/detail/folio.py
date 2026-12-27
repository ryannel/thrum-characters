"""Close-range book study and independent mesh measurements after glTF reload."""

import argparse
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector
from ....receipts import atomic_write_json, sha256_file
from ....verify.glb_audit import parse_glb_chunks
from ...master import populate, save
from ...runtime import restore_tangents
from ...review import look, setup
from ..geometry import Lot, install_palette
from ..cell import triangles
from ..plan import Plan
from ..package import stats
from .finish import Finish, dress, repair_bevel_uv
from .volume import standing, lying
from .library import validate, ITEMS

SIZES = [
    (-0.174, 0.017, 0.041, 0.163, 0.222, 22, 0),
    (-0.126, 0.005, 0.056, 0.193, 0.271, 6, 0),
    (-0.067, -0.004, 0.063, 0.199, 0.297, 3, 0),
    (0.003, 0.005, 0.047, 0.175, 0.247, 13, 0),
    (0.053, 0.012, 0.034, 0.151, 0.22, 29, 0),
    (0.09, 0.006, 0.052, 0.18, 0.265, 25, 0.038),
    (0.181, 0.017, 0.039, 0.159, 0.217, 14, 0),
]
VIEWS = {
    "angle": ((0.332, -0.511, 0.342), (-0.012, 0.052, 0.158), 44),
    "profile": ((0.13, -0.221, 0.524), (-0.044, 0.012, 0.196), 59),
    "gilt": ((-0.203, -0.243, 0.211), (-0.011, 0.005, 0.172), 62),
    "bands": ((0.131, -0.167, 0.199), (-0.031, -0.018, 0.172), 64),
    "top": ((0.016, -0.097, 0.443), (-0.031, 0.003, 0.272), 58),
    "tail": ((0.392, 0.521, 0.38), (0.023, 0.132, 0.162), 46),
    "stack": ((0.444, -0.152, 0.174), (0.313, 0.056, 0.073), 40),
    "wide": ((0.589, -0.911, 0.451), (0.028, 0.052, 0.14), 55),
}


def build(out, lib, maps):
    out.mkdir(exist_ok=True, parents=True)
    lib_sha = validate(lib)
    install_palette()
    s = Lot(Plan(dict(id="Edition", width=1.0), 0, "full"))
    s.detail = Finish(lib)
    s.select("Table", 0.003)
    s.box("FumedOak", 0, 0.112, -0.033, 2.4, 1.3, 0.066)
    s.select("Background")
    s.box("DeepSage", 0, 0.646, 0.345, 3, 0.037, 2.38)
    notes = []
    for i, (x, y, w, d, h, n, lean) in enumerate(SIZES):
        s.select(f"Book{i}")
        rec = standing(s, x, y, 0, w, d, h, n, lean, 2)
        notes.append(dict(id=s.key, x=x, y=y, lean=lean, edition=n, **rec))
    z = 0
    for i, (w, d, h, turn, n) in enumerate(
        [
            (0.286, 0.19, 0.042, -0.13, 21),
            (0.268, 0.18, 0.032, 0.093, 10),
            (0.249, 0.165, 0.044, -0.017, 18),
        ]
    ):
        s.select(f"Pile{i}")
        z += lying(s, 0.382, 0.109, z, w, d, h, turn, n, 2)
    populate(s, maps)
    dress(s)
    save(out, 1.0, finish_uv=repair_bevel_uv)
    path = out / "building.glb"
    tangent = restore_tangents(path)
    measured = measure(path, notes)
    data = dict(
        glb_sha256=sha256_file(path),
        blend_sha256=sha256_file(out / "master.blend"),
        material_sources=ITEMS,
        material_library=lib_sha,
        volumes=notes,
        measured=measured,
        restored_tangents=tangent["restored_tangents"],
        **stats(parse_glb_chunks(path)[0]),
    )
    atomic_write_json(out / "building.json", data)
    print("Roundness", measured, flush=True)
    if not all(r["passed"] for r in measured):
        raise ValueError("Check spine and paper measurements")


def measure(path, notes):
    doc, blob = parse_glb_chunks(path)
    by_name = {
        (name, doc["materials"][mat]["name"]): attributes["POSITION"]
        for name, mat, attributes, _ in triangles(doc, blob)
    }
    results = []
    for r in notes:
        if r["lean"]:
            continue
        pos = by_name[r["id"], "Spine"][:, [0, 2, 1]] * [1, -1, 1]
        x, y, z = pos.T
        u = x - r["x"] - 0.5 * r["width"]
        v = y - r["y"]
        # The base strip between the end cap and the first raised band.
        select = (np.abs(z - 0.0044) < 0.00001) & (v < 0.00005)
        pts = np.unique(np.round(np.stack((u[select], v[select]), axis=1), 7), axis=0)
        A = np.column_stack([2 * pts, np.ones(len(pts))])
        a, b, c = np.linalg.lstsq(A, (pts**2).sum(1), rcond=None)[0]
        radius = np.sqrt(c + a * a + b * b)
        dist = np.hypot(pts[:, 0] - a, pts[:, 1] - b)
        err = float(abs(dist - radius).max())
        arc = float(np.degrees(2 * np.arcsin(np.ptp(pts[:, 0]) / (2 * radius))))
        sag = float(np.ptp(pts[:, 1]))
        beads = []
        for t in r["stations"]:
            select = (np.abs(z - r["height"] * t) < 0.00001) & (np.abs(u) < 0.00002)
            beads.append(float(-v[select].min() - sag))
        paper = by_name[r["id"], "Deckle"]
        front = -paper[:, 2] - r["y"]
        concavity = float(np.ptp(front[front > r["depth"] * 0.52]))
        results.append(
            dict(
                id=r["id"],
                samples=len(pts),
                arc_degrees=round(arc, 3),
                crown_mm=round(sag * 1000, 3),
                paper_curve_mm=round(concavity * 1000, 3),
                radius_mm=round(float(radius) * 1000, 3),
                max_error_mm=round(err * 1000, 6),
                bands_mm=[round(v * 1000, 3) for v in beads],
                passed=bool(
                    len(pts) >= 25
                    and abs(arc - r["angle"]) < 0.03
                    and err < 0.00001
                    and concavity > 0.0015
                    and min(beads) > 0.0009
                ),
            )
        )
    return results


def photograph(out, views, width, samples, clay=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    glb = out / "building.glb"
    bpy.ops.import_scene.gltf(filepath=str(glb.resolve()))
    if clay:
        mat = bpy.data.materials.new("Porcelain")
        mat.use_nodes = True
        mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (
            0.51,
            0.49,
            0.42,
            1,
        )
        for obj in bpy.context.scene.objects:
            if "Book" in obj.name or "Pile" in obj.name:
                for slot in obj.material_slots:
                    slot.material = mat
    sc, sun = setup(width, samples)
    sc.render.use_persistent_data = True
    sc.render.resolution_y = round(width * 0.65625)
    sc.render.threads = 5
    sc.render.resolution_percentage = 100
    sc.camera.data.clip_start = 0.004
    sc.view_settings.exposure = 0.359
    sc.cycles.sample_clamp_indirect = 7
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = 0.292
    sun.data.energy = 0.42
    look(sun, (-0.4, 0.1, -0.7))
    next(o for o in sc.objects if o.name == "Plane").location.z = -0.131

    def boxlight(loc, aim, color, power, w, h):
        b = bpy.data.lights.new("Softbox", type="AREA")
        b.energy = power
        b.shape = "RECTANGLE"
        b.size = w
        b.size_y = h
        b.color = color
        o = bpy.data.objects.new("Softbox", b)
        sc.collection.objects.link(o)
        o.location = loc
        look(o, Vector(aim) - Vector(loc))

    boxlight((-0.533, -0.23, 0.42), (0, 0, 0.142), (1, 0.793, 0.615), 13, 0.268, 0.48)
    boxlight((0.14, 0.381, 0.597), (0, 0.1, 0.132), (0.79, 0.875, 1), 12, 0.384, 0.42)
    boxlight(
        (0.36, -0.429, 0.278), (0, 0.042, 0.148), (1, 0.902, 0.814), 3.7, 0.32, 0.49
    )
    for name in views:
        loc, aim, lens = VIEWS[name]
        sc.camera.location = loc
        sc.camera.data.lens = lens
        look(sc.camera, Vector(aim) - Vector(loc))
        target = out / (name + ("-clay" if clay else "") + ".png")
        sc.render.filepath = str(target.resolve())
        bpy.ops.render.render(write_still=True)
        atomic_write_json(
            target.with_suffix(".json"),
            dict(
                glb=sha256_file(glb),
                clay=clay,
                pose=[loc, aim, lens],
                width=width,
                samples=samples,
                digest=sha256_file(target),
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("views", nargs="*")
    cli.add_argument("--library", type=Path)
    cli.add_argument("--maps", type=Path)
    cli.add_argument("--width", type=int, default=1256)
    cli.add_argument("--samples", type=int, default=12)
    cli.add_argument("--clay", action="store_true")
    opt = cli.parse_args()
    if opt.library and opt.maps:
        build(opt.out, opt.library, opt.maps)
    if opt.views:
        photograph(opt.out, opt.views, opt.width, opt.samples, opt.clay)
