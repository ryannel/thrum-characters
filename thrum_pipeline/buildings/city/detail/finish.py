"""Shared centimetre-scale surface treatments and explicit UVs in the Blender master."""

from dataclasses import dataclass, field
import json
from pathlib import Path
from mathutils import Vector
from ...surfaces import MATERIALS
from ...master import linear

# Each entry supplies tint, fallback roughness, metallic, tile ID and repeat, in metres.
# A None repeat denotes explicit UVs. Colour, OpenGL normal and packed roughness
# are separate inputs. No diffuse texture contains the lighting of the room.
SPEC = {
    "FumedOak": ("e6cab1", 0.46, 0, "Wood049", (1.58, 0.98)),
    "OldWalnut": ("ffe8cf", 0.42, 0, "Wood051", (1.46, 1.08)),
    "Floorboard": ("e2c6b0", 0.57, 0, "WoodFloor051", (3.7, 3.7)),
    "Limewash": ("fff5dc", 0.83, 0, "Plaster001", (2.36, 2.36)),
    "DeepSage": ("8a9785", 0.84, 0, "Plaster001", (2.36, 2.36)),
    "IvoryPaint": ("eee7d6", 0.476, 0, None, (1, 1)),
    "Leather": ("fffcef", 0.48, 0, "Leather037", (0.364, 0.364)),
    "BottlePaint": ("304139", 0.47, 0.05, None, (1, 1)),
    "SofaLinen": ("626357", 0.89, 0, "Fabric041", (0.342, 0.342)),
    "WovenWool": ("b47145", 0.89, 0, "Fabric017", (0.39, 0.39)),
    "WovenFawn": ("d9ccac", 0.91, 0, "Fabric041", (0.36, 0.36)),
    "Plaid": ("e4d8c6", 0.9, 0, "Fabric080", (0.916, 0.458)),
    "Piping": ("46463a", 0.91, 0, None, (1, 1)),
    "AgedBrass": ("bc9764", 0.36, 0.74, None, (1, 1)),
    "Ceramic": ("d8d1b3", 0.187, 0, None, (1, 1)),
    "Celadon": ("689183", 0.21, 0, None, (1, 1)),
    "Earthenware": ("674437", 0.61, 0, None, (1, 1)),
    "Tea": ("3b1c0c", 0.09, 0.06, None, (1, 1)),
    "Newsprint": ("cac1a5", 0.89, 0, None, (1, 1)),
    "GiltEdges": ("9f7d4a", 0.55, 0.29, None, (1, 1)),
    "PageBlock": ("cbb690", 0.86, 0, None, (1, 1)),
    "Calfskin": ("523028", 0.51, 0, None, (1, 1)),
    "InkGreen": ("24382e", 0.64, 0, None, (1, 1)),
    "OliveLeaf": ("4b613d", 0.54, 0, None, (1, 1)),
    "FreshLeaf": ("70834d", 0.54, 0, None, (1, 1)),
    "DarkLeaf": ("253d29", 0.54, 0, None, (1, 1)),
    "Stem": ("5c5831", 0.64, 0, None, (1, 1)),
    "Shade": ("d5bc8d", 0.91, 0, "Fabric041", (0.28, 0.28)),
    "CastIron": ("242320", 0.42, 0.51, None, (1, 1)),
    "Spine": ("ffffff", 0.49, 0.03, "Spine", None),
    "Bindings": ("ffffff", 0.55, 0.03, "Bindings", None),
    "Textile": ("ffffff", 0.84, 0, "Textile", None),
    "Deckle": ("ffffff", 0.78, 0, "Deckle", None),
    "Headband": ("bc9265", 0.65, 0.009, None, (1, 1)),
    "Backs": ("ffffff", 0.58, 0.025, "Backs", None),
    "Jackets": ("ffffff", 0.568, 0.04, "Jackets", None),
    "Spread": ("ffffff", 0.876, 0, "Spread", None),
}
for k in ("445364", "447568", "206987", "435922", "341075", "680640", "680827"):
    SPEC["Print" + k] = ("ffffff", 0.9 if k[0] in "24" else 0.739, 0, k, None)


@dataclass
class Finish:
    folder: Path
    close_stock: bool = True
    polygons: dict = field(default_factory=dict)
    smooth: set = field(default_factory=set)

    def __post_init__(self):
        manifest = json.loads((self.folder / "ready.json").read_text())
        self.bindings = []
        self.textile = "textile.json" in manifest["maps"]
        if "bindings.json" in manifest["maps"]:
            self.bindings = json.loads((self.folder / "bindings.json").read_text())[
                "pieces"
            ]
        for name, (color, rough, metal, *_) in SPEC.items():
            MATERIALS[name] = (color, rough, metal, None)


def patch(s, mat, points, tex, faces=((0, 1, 2, 3),), smooth=False):
    """Keep authored UVs with this face through bevel removal and triangulation."""
    base = len(s.part.faces)
    table = s.detail.polygons.setdefault(s.key, {})
    for j, f in enumerate(faces):
        if tex is not None:
            table[base + j] = [tex[i] for i in f]
        if smooth:
            s.detail.smooth.add((s.key, base + j))
    s.mesh(mat, points, faces)


def tile(i, nx, ny, gutter=0.025):
    a, b = i % nx, i // nx
    x0, x1 = (a + gutter) / nx, (a + 1 - gutter) / nx
    y0, y1 = 1 - (b + 1 - gutter) / ny, 1 - (b + gutter) / ny
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def image_node(tree, base, key, pos, raw=False):
    import bpy

    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = bpy.data.images.load(
        str((base / (key + ".jpg")).resolve()), check_existing=True
    )
    if raw:
        node.image.colorspace_settings.name = "Non-Color"
    node.location = pos
    return node.outputs[0]


def surface(mat, folder):
    color, r, m, stock, span = SPEC[mat.name]
    if not stock:
        return
    tree = mat.node_tree
    bs = tree.nodes.get("Principled BSDF")
    multi = bool(span) or stock in ("Spine", "Bindings", "Textile")
    tex = image_node(tree, folder, stock + ("_C" if multi else ""), (-1070, 190))
    if color != "ffffff":
        mix = tree.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.location = (-560, 160)
        mix.inputs[0].default_value = 1
        mix.inputs[7].default_value = [*linear(color), 1]
        tree.links.new(tex, mix.inputs[6])
        tex = mix.outputs[2]
    tree.links.new(tex, bs.inputs["Base Color"])
    if not multi:
        return
    norma = image_node(tree, folder, stock + "_N", (-1070, -574), True)
    normal = tree.nodes.new("ShaderNodeNormalMap")
    normal.location = (-549, -604)
    normal.inputs["Strength"].default_value = (
        0.59 if stock.startswith("Fabric") else 0.72
    )
    tree.links.new(norma, normal.inputs["Color"])
    tree.links.new(normal.outputs[0], bs.inputs["Normal"])
    packed = image_node(tree, folder, stock + "_M", (-1070, -177), True)
    split = tree.nodes.new("ShaderNodeSeparateColor")
    split.location = (-544, -234)
    tree.links.new(packed, split.inputs[0])
    tree.links.new(split.outputs[1], bs.inputs["Roughness"])
    tree.links.new(split.outputs[2], bs.inputs["Metallic"])


def dress(s):
    import bpy

    for name in SPEC:
        if (name == "Textile" and not s.detail.textile) or (
            name == "Bindings" and not s.detail.bindings
        ):
            continue
        surface(bpy.data.materials[name], s.detail.folder)
    lining = {
        "Stucco": "Limewash",
        "Plaster": "Limewash",
        "Cream": "Limewash",
        "Ivory": "IvoryPaint",
        "Sage": "DeepSage",
    }
    timber = {
        "Oak": "FumedOak",
        "Mahogany": "OldWalnut",
        "Forest": "BottlePaint",
        "Marine": "BottlePaint",
        "Brass": "AgedBrass",
    }
    for ob in bpy.context.scene.objects:
        key = ob.name
        role = key.rsplit(".", 1)[-1]
        mesh = ob.data
        repl = {}
        if role in {
            "Slab",
            "Lining",
            "Linings",
            "LiningLeft",
            "LiningSides",
            "InsideTrim",
            "Partitions",
            "Portals",
        }:
            repl = {**lining, "Floor": "Floorboard"}
        if role in {
            "Cabinets",
            "Counter",
            "Tables",
            "Beds",
            "Chairs",
            "Piano",
            "Registers",
            "Register",
            "Kitchen",
            "Lamps",
            "Textiles",
            "Stair",
            "Rail",
            "Panels",
            "Art",
            "Under",
            "Treads",
            "Stringers",
            "Stove",
            "Cushions",
            "Counters",
            "Shelves",
            "Stock",
            "Dressings",
            "Furniture",
            "StillLife",
        }:
            repl = timber
        for slot in ob.material_slots:
            target = repl.get(slot.material.name)
            if target:
                slot.material = bpy.data.materials[target]
        if key not in s.detail.polygons and not any(
            m.name in SPEC for m in mesh.materials
        ):
            continue
        uv = mesh.uv_layers.active
        explicit = s.detail.polygons.get(key, {})
        mats = [m.name for m in mesh.materials]
        for face in mesh.polygons:
            mat = mats[face.material_index]
            if (key, face.index) in s.detail.smooth:
                face.use_smooth = True
            if face.index in explicit:
                for i, q in zip(face.loop_indices, explicit[face.index], strict=True):
                    uv.data[i].uv = q
                continue
            if mat not in SPEC:
                continue
            span = SPEC[mat][-1]
            if not span:
                raise ValueError(f"{mat} on {key} is missing a print area")
            n = face.normal
            axis = max(range(3), key=lambda j: abs(n[j]))
            wood = mat in ("OldWalnut", "FumedOak")
            if wood:
                edges = [
                    mesh.vertices[a].co - mesh.vertices[b].co for a, b in face.edge_keys
                ]
                grain = max(edges, key=lambda e: e.length_squared).normalized()
                across = n.cross(grain)
            for i in face.loop_indices:
                p = mesh.vertices[mesh.loops[i].vertex_index].co + Vector(ob.location)
                x, y, z = p
                u, v = ((y, z), (x, z), (x, y))[axis]
                if mat == "Floorboard":
                    u, v = y, -x
                if wood:
                    u, v = grain.dot(p), across.dot(p)
                uv.data[i].uv = (u / span[0], v / span[1])
        mesh["preserve_uv"] = True
        mesh.update()
    bpy.context.scene["materials_credit"] = (
        "ambientCG and The Metropolitan Museum of Art, CC0. See the building material receipt."
    )


def repair_bevel_uv(obj):
    """Project new, degenerate edge strips after applying the live bevel modifier."""
    mesh = obj.data
    if not mesh.get("preserve_uv"):
        return
    uv = mesh.uv_layers.active
    for face in mesh.polygons:
        if face.area > 0.00055:
            continue
        corners = list(face.loop_indices)
        a, b, c = (uv.data[i].uv for i in corners)
        if abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) > 1e-10:
            continue
        k = max(range(3), key=lambda j: abs(face.normal[j]))
        for i in corners:
            x, y, z = mesh.vertices[mesh.loops[i].vertex_index].co
            uv.data[i].uv = ((y, z), (x, z), (x, y))[k]
