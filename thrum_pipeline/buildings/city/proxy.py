"""Generate a single-material background mesh. Bake only from the actual local shell GLB."""

from pathlib import Path
from time import perf_counter
import argparse
import json
import sys
import cv2
import numpy as np
from ...receipts import atomic_write_json
from .cell import Buffer, triangles, read_lots
from .plan import Plan
from .credits import fields
from .timber import TimberPlan


def projection(scene, source, blob, width, height, ppm, side=False, left=False):
    """Reuse the native character rasterizer for a two-layer albedo projection."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "pipeline"))
    try:
        from raster import raster, interp
    finally:
        sys.path.pop(0)
    w, h = round(width * ppm), round(height * ppm)
    verts, uv, faces, slots = [], [], [], []
    glass = []
    n = 0
    for name, m, attrs, ix in scene:
        if (
            name.startswith("Road.")
            or name.endswith(".Canvas")
            or (
                ".Roof." in name
                and not name.endswith(
                    (
                        "Cornice",
                        "Drain",
                        "Dormers",
                        "Roundel",
                        "Turret",
                        "Pediment",
                        "Carving",
                        "Oculus",
                        "Hoist",
                    )
                )
            )
        ):
            continue
        if side and not name.startswith(side + "."):
            continue
        v = attrs["POSITION"].copy()
        if left:
            v[:, 0], v[:, 2] = width + v[:, 2].copy(), -v[:, 0].copy()
        elif side:
            v[:, 0], v[:, 2] = -v[:, 2].copy(), v[:, 0].copy()
        v[:, 0] = v[:, 0] * w / width - 0.5
        v[:, 1] = h - 0.5 - v[:, 1] * h / height
        verts.append(v)
        uv.append(attrs["TEXCOORD_0"])
        if source["materials"][m].get("alphaMode") == "BLEND":
            glass.append(ix + n)
        else:
            faces.append(ix + n)
            slots.extend([m] * len(ix))
        n += len(v)
    verts, uv, faces = map(np.concatenate, (verts, uv, faces))
    slots = np.asarray(slots)
    hit, bary, depth = raster(verts, faces, w, h)
    mask = hit >= 0
    texel = interp(uv, faces, hit[mask], bary[mask])
    ids = slots[hit[mask]]
    img = np.full((h, w, 3), 45, np.uint8)
    rgb = np.zeros((len(ids), 3), np.float32)
    # Group by tile, independently of the material's tint, and sample repeat UVs.
    tones = []
    keys = []
    for mat in source["materials"]:
        pbr = mat["pbrMetallicRoughness"]
        tones.append(np.power(pbr.get("baseColorFactor", [1.0] * 4)[:3], 1 / 2.2))
        keys.append(pbr.get("baseColorTexture", {}).get("index", -1))
    keys = np.array(keys)[ids]
    rgb[:] = 255.0
    for key in np.unique(keys):
        if key < 0:
            continue
        image = source["images"][source["textures"][key]["source"]]
        view = source["bufferViews"][image["bufferView"]]
        raw = np.frombuffer(
            blob, np.uint8, count=view["byteLength"], offset=view["byteOffset"]
        )
        tile = cv2.imdecode(raw, cv2.IMREAD_COLOR)[:, :, ::-1]
        iy = keys == key
        jj = ((texel[iy] % 1) * np.array([tile.shape[1], tile.shape[0]])).astype(
            np.int32
        )
        rgb[iy] = tile[jj[:, 1] % tile.shape[0], jj[:, 0] % tile.shape[1]]
    img[mask] = np.clip(rgb * np.asarray(tones)[ids], 0, 255).astype(np.uint8)
    if glass:
        _, _, pane = raster(verts, np.concatenate(glass), w, h)
        g = (pane > depth) & (pane > -9999)
        img[g] = 0.59 * img[g] + np.array([14, 21, 27])
    return img


class Atlas:
    """Front and end elevations plus flat swatches in a single clamped atlas."""

    def __init__(self, front, end, reverse=None):
        h, w = front.shape[:2]
        self.offset = w + 12
        self.end_width = end.shape[1] if end is not None else 0
        self.left_offset = self.offset + self.end_width + 12
        self.left_width = 0 if reverse is None else reverse.shape[1]
        self.image = np.zeros(
            (
                h + 96,
                max(
                    2980 if reverse is not None else 2576,
                    w + self.end_width + self.left_width + 32,
                ),
                3,
            ),
            np.uint8,
        )
        if reverse is not None:
            self.image[:h, self.left_offset : self.left_offset + self.left_width] = (
                reverse
            )
        self.image[:h, :w] = front
        self.image[:h, w : self.offset] = front[:, -1:]
        if end is not None:
            self.image[:h, self.offset : self.offset + self.end_width] = end
        self.swatches = {}
        self.v = []
        self.n = []
        self.uv = []
        self.f = []
        self.scale = np.array(self.image.shape[:2][::-1], float)
        self.front = np.array([w, h]) / self.scale
        self.side = np.array([self.end_width, h]) / self.scale

    def roof_swatches(self, doc, blob):
        """Keep the original tile courses on even the four-triangle roofs."""
        slot = next(
            (m for m in doc["materials"] if m["name"] in ("Slate", "Pantiles")), None
        )
        if not slot:
            return None
        index = slot["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        im = doc["images"][doc["textures"][index]["source"]]
        view = doc["bufferViews"][im["bufferView"]]
        raw = np.frombuffer(
            blob, np.uint8, count=view["byteLength"], offset=view["byteOffset"]
        )
        tex = cv2.imdecode(raw, cv2.IMREAD_COLOR)[:, :, ::-1]
        stamp = cv2.resize(tex, (30, 30), interpolation=cv2.INTER_AREA)
        x = int(self.scale[0]) - 132
        y = int(self.scale[1]) - 93
        self.image[y : y + 90, x : x + 120] = np.tile(stamp, (3, 4, 1))
        # Sample inset to protect the edge at small mip levels.
        return (
            np.asarray([[6, 82], [114, 82], [114, 7], [6, 7]]) + [x, y]
        ) / self.scale

    def leaf_swatches(self):
        # Use a small strip of the existing atlas, no second material or alpha sorting.
        rng = np.random.default_rng(41342)
        tex = []
        for k, rgb in enumerate([(57, 80, 31), (70, 97, 37), (88, 110, 41)]):
            tile = rng.standard_normal((82, 82), dtype=np.float32) * 0.107
            for scale, amp in [(34, 0.315), (11, 0.19), (5, 0.201)]:
                tile += (
                    cv2.resize(
                        rng.standard_normal((scale, scale), dtype=np.float32),
                        (82, 82),
                        interpolation=cv2.INTER_CUBIC,
                    )
                    * amp
                )
            shade = np.clip(1 + tile, 0.28, 1.72)
            x = int(self.scale[0]) - 140 - 85 * (k + 1)
            y = int(self.scale[1]) - 89
            self.image[y : y + 82, x : x + 82] = shade[:, :, None] * rgb
            tex.append((np.array([[40, 73], [8, 9], [73, 8]]) + [x, y]) / self.scale)
        self.margin = 401
        if len(self.swatches) * 72 > self.scale[0] - self.margin:
            raise ValueError("Increase atlas resolution for the foliage strip")
        return tex

    def face(self, points, color=None, uv=None):
        n = len(self.v)
        if uv is None:
            if color not in self.swatches:
                x = len(self.swatches) * 72 + 36
                y = self.image.shape[0] - 46
                if x + 36 > self.image.shape[1] - getattr(self, "margin", 144):
                    raise ValueError("Increase pixels per metre for the colour strip")
                self.image[y - 40 : y + 40, x - 36 : x + 36] = color
                self.swatches[color] = [x / self.scale[0], y / self.scale[1]]
            uv = [self.swatches[color]] * len(points)
        v = np.asarray(points)[:, [0, 2, 1]] * [1, 1, -1]
        normal = np.cross(v[1] - v[0], v[2] - v[0])
        normal /= np.linalg.norm(normal)
        self.n.extend([normal] * len(v))
        self.v.extend(v)
        self.uv.extend(uv)
        self.f.extend((n, n + j, n + j + 1) for j in range(1, len(v) - 1))

    def walls(
        self, x1, x2, y1, y2, z0, z1, color, front=None, end=None, top=True, left=None
    ):
        a, b, c, d = [(x, y, z0) for x, y in [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]]
        e, f, g, h = [(x, y, z1) for x, y, _ in [a, b, c, d]]
        self.face([a, b, f, e], color, front)
        self.face([b, c, g, f], color, end)
        self.face([c, d, h, g], color)
        self.face([d, a, e, h], color, left)
        if top:
            self.face([e, f, g, h], color)

    def save(self, out, notice=None):
        b = Buffer()
        if notice:
            b.doc["asset"]["copyright"] = notice
        ok, jpeg = cv2.imencode(
            ".jpg", self.image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]
        )
        if not ok:
            raise ValueError("Atlas encoding failed")
        b.doc.update(
            images=[dict(bufferView=b.push(jpeg.tobytes()), mimeType="image/jpeg")],
            textures=[dict(source=0, sampler=0)],
            samplers=[dict(wrapS=33071, wrapT=33071)],
            materials=[
                dict(
                    name="Block atlas",
                    pbrMetallicRoughness=dict(
                        baseColorTexture=dict(index=0),
                        metallicFactor=0,
                        roughnessFactor=0.81,
                    ),
                )
            ],
        )
        b.mesh(
            "Distant street",
            0,
            dict(
                POSITION=np.array(self.v),
                NORMAL=np.array(self.n),
                TEXCOORD_0=np.array(self.uv),
            ),
            np.array(self.f),
        )
        return b.save(out / "far.glb")


def timber_proxy(atlas, p, w, h):
    """Preserve measured ridges, gables and tower silhouettes at street distance."""

    def projected(points):
        return np.array([[x / w, 1 - z / h] for x, _, z in points]) * atlas.front

    def front(lo, hi, base, top):
        return projected([(lo, 0, base), (hi, 0, base), (hi, 0, top), (lo, 0, top)])

    tile, wall, timber = (121, 71, 56), (177, 134, 111), (54, 41, 38)
    x, u = p.offset, p.offset + p.w
    z, d = p.height, p.depth
    g = p.lot["gable"]
    if g:
        t = p.tower_width
        a, b = x + t, u - t
        cx = x + g["center"]
        ridge = g["apex"] + 0.193
        triangle = [(a, 0, z), (b, 0, z), (cx, 0, ridge)]
        atlas.face(triangle, uv=projected(triangle))
        atlas.face([(a, d, z), (cx, d, ridge), (b, d, z)], wall)
        atlas.face([(a, 0, z), (cx, 0, ridge), (cx, d, ridge), (a, d, z)], tile)
        atlas.face([(cx, 0, ridge), (b, 0, z), (b, d, z), (cx, d, ridge)], tile)
        if t:
            for lo, hi in ((x, a), (b, u)):
                v = z + 1.91
                atlas.walls(
                    lo,
                    hi,
                    -0.262,
                    2.185,
                    z - 0.208,
                    v,
                    timber,
                    front(lo, hi, z - 0.208, v),
                    top=False,
                )
                atlas.face(
                    [(lo, 2.185, z), (hi, 2.185, z), (hi, d, z), (lo, d, z)], tile
                )
                m = (lo + hi) * 0.5
                peak = (m, 0.942, v + 0.927)
                rim = [
                    (lo - 0.234, -0.483, v),
                    (hi + 0.234, -0.483, v),
                    (hi + 0.234, 2.37, v),
                    (lo - 0.234, 2.37, v),
                ]
                for start, stop in zip(rim, rim[1:] + rim[:1]):
                    atlas.face([start, stop, peak], tile)
                atlas.walls(
                    m - 0.046, m + 0.046, 0.89, 0.995, peak[2], v + 1.45, timber
                )
        if p.lot.get("stacks"):
            x0 = x + p.w * 0.64
            atlas.walls(
                x0 - 0.335,
                x0 + 0.335,
                d * 0.726 - 0.531,
                d * 0.726 + 0.531,
                ridge - 1.42,
                ridge + 0.318,
                wall,
            )
    else:
        ridge = z + 1.853
        a, b, c, e = (x, 0, z), (u, 0, z), (u, d, z), (x, d, z)
        r, t = (x, d / 2, ridge), (u, d / 2, ridge)
        atlas.face([a, b, t, r], tile)
        atlas.face([r, t, c, e], tile)
        atlas.face([a, r, e], wall)
        atlas.face([b, c, t], wall)
        atlas.walls(x, u, -0.188, 0.02, z - 0.14, z + 0.051, timber)
        if p.lot.get("stacks", True):
            atlas.walls(
                x + 0.147,
                x + 0.814,
                d * 0.472 - 0.54,
                d * 0.472 + 0.54,
                ridge - 0.37,
                ridge + 0.784,
                wall,
            )
            for k in (-1, 0, 1):
                y = d * 0.472 + k * 0.352
                atlas.walls(
                    x + 0.357,
                    x + 0.604,
                    y - 0.123,
                    y + 0.123,
                    ridge + 0.784,
                    ridge + 1.107,
                    wall,
                )
        n = p.lot.get("dormers", 0)
        for k in range(n):
            a = x + p.w * (k + 0.5) / n
            b = min(1.784, p.w * 0.72 / n) * 0.5 + 0.081
            atlas.walls(
                a - b,
                a + b,
                0.906,
                4.35,
                z + 0.23,
                z + 1.316,
                timber,
                front(a - b, a + b, z + 0.23, z + 1.316),
            )
            atlas.walls(
                a - b - 0.061, a + b + 0.061, 0.776, 4.48, z + 1.302, z + 1.402, tile
            )


def relief(atlas, p):
    """Silhouettes and cast shadows that a flat elevation cannot reproduce."""
    from ..surfaces import MATERIALS
    from .geometry import PALETTE

    x = p.offset
    for storey in p.lot["floors"]:
        for u, sill, w, _ in storey:
            lo = x + u - w / 2 - 0.135
            hi = x + u + w / 2 + 0.135
            # One folded strip makes the projection visible from above and below.
            a, b, c, d = [
                (i, j, sill) for i, j in [(lo, -0.164), (hi, -0.164), (hi, 0), (lo, 0)]
            ]
            e, f, g, h = [(i, j, sill - 0.124) for i, j, _ in [a, b, c, d]]
            tint = (192, 169, 134)
            for face in [
                [a, b, c, d],
                [e, f, b, a],
                [h, g, f, e],
                [e, a, d, h],
                [f, g, c, b],
            ]:
                atlas.face(face, tint)
    if "awning" not in p.lot.get("extras", []):
        return
    paint = (MATERIALS | PALETTE)[p.lot["paint"]][0]
    shade = tuple(int(paint[i : i + 2], 16) for i in [0, 2, 4])
    n = 2 * round(p.w / 1.065) + 1
    step = (p.w - 0.538) / n
    high = p.levels[1] - 0.571
    base = max(2.542, high - 0.568)
    for k in range(n):
        low = x + 0.269 + step * k
        u = low + step
        tint = shade if k % 2 == 0 else (248, 237, 214)
        top = [
            (low, -1.34, base),
            (u, -1.34, base),
            (u, -0.209, high),
            (low, -0.209, high),
        ]
        atlas.face(top, tint)
        atlas.face(top[::-1], tint)
        atlas.face(
            [(low, -1.34, base - 0.137), (u, -1.34, base - 0.137), top[1], top[0]], tint
        )


def proxy(directory, ppm=56):
    start = perf_counter()
    manifest, source, blob = read_lots(directory)
    plans = []
    for lot in manifest["lots"]:
        if lot["mode"] == "public":
            continue
        data = json.loads((directory / lot["path"] / "building.json").read_text())
        if data["glb_sha256"] != lot["glb_sha256"]:
            raise ValueError("Review stale lot package")
        from .harbour.plan import House

        kind = {"timber": TimberPlan, "harbour": House}.get(
            data["design"].get("family"), Plan
        )
        plans.append(kind(data["design"], lot["offset"], "shell"))
    w = manifest["length"]
    h = max(getattr(p, "top", p.height) for p in plans) + 2.23
    if manifest.get("family") == "harbour":
        ppm = min(ppm, max(16, int(4020 / (w + plans[-1].depth + plans[0].depth))))
    if not 16 <= ppm <= 128 or w * h * ppm**2 > 9_000_000:
        raise ValueError("Use a smaller cell or reduce the atlas resolution")
    scene = list(triangles(source, blob))
    front = projection(scene, source, blob, w, h, ppm)
    end = projection(scene, source, blob, plans[-1].depth, h, ppm, plans[-1].id)
    left = None
    if plans[0].lot.get("left_corner") or manifest.get("family") == "harbour":
        left = projection(
            scene, source, blob, plans[0].depth, h, ppm, plans[0].id, True
        )
    atlas = Atlas(front, end, left)
    roof_uv = atlas.roof_swatches(source, blob)

    slate = (76, 77, 83)
    brick = (135, 79, 56)
    light = (192, 169, 134)
    for p in plans:
        x = p.offset
        u = x + p.w
        z, d = p.height, p.depth
        finish = {
            "Mint": (178, 181, 154),
            "Cream": (222, 186, 133),
            "Peach": (222, 143, 109),
            "Bath": (209, 180, 143),
            "BrownBrick": (109, 79, 61),
        }.get(p.lot["finish"], brick)
        uv = (
            np.array(
                [
                    [(x + 0.01) / w, 1],
                    [(u - 0.01) / w, 1],
                    [(u - 0.01) / w, 1 - z / h],
                    [(x + 0.01) / w, 1 - z / h],
                ]
            )
            * atlas.front
        )
        side = None
        if p == plans[-1]:
            side = np.array(
                [[0, 1], [1, 1], [1, 1 - z / h], [0, 1 - z / h]]
            ) * atlas.side + [atlas.offset / atlas.scale[0], 0]
        reverse = None
        if p == plans[0] and left is not None:
            reverse = (
                np.array([[0, 1], [1, 1], [1, 1 - z / h], [0, 1 - z / h]])
                * np.array(left.shape[:2][::-1])
                + [atlas.left_offset, 0]
            ) / atlas.scale
        if isinstance(p, House):
            finish = tuple(int(p.lot["wall"][i : i + 2], 16) for i in (0, 2, 4))
        if manifest.get("public_space") or "awning" in p.lot.get("extras", []):
            relief(atlas, p)
        atlas.walls(x, u, 0, d, 0, z, finish, uv, side, False, reverse)
        atlas.walls(x, u, 0, d, -0.20, 0, (87, 76, 67), top=False)
        if isinstance(p, House):
            from .harbour.distant import shells

            shells(atlas, p, w, h, roof_uv)
            continue
        if isinstance(p, TimberPlan):
            timber_proxy(atlas, p, w, h)
            continue
        atlas.walls(x, u, -0.236, 0.015, z - 0.12, z + 0.062, light)
        atlas.walls(
            x + 0.08,
            u - 0.08,
            -0.29,
            0.018,
            p.levels[1] + 0.049,
            p.levels[1] + 0.169,
            slate,
        )
        atlas.walls(x, x + p.elbow, d, d + p.extra, -0.2, z + 0.33, brick)
        rise = 1.7 if len(p.levels) == 3 else 2.12
        ridge = z + rise + 0.12
        a, b, c, e = (x, 0, z), (u, 0, z), (u, d, z), (x, d, z)
        r, t = (x, d / 2, ridge), (u, d / 2, ridge)
        atlas.face([a, b, t, r], slate, roof_uv)
        atlas.face([c, e, r, t], slate, roof_uv)
        atlas.face([a, r, e], finish)
        atlas.face([b, c, t], finish)
        for i in range(1 + int(p.lot["finish"] in ("Brick", "Bath"))):
            cx = x + 0.39 if not i else u - 0.39
            top = ridge + 0.82 + i * 0.17
            atlas.walls(
                cx - 0.293,
                cx + 0.293,
                d * 0.46 - 0.651,
                d * 0.46 + 0.651,
                ridge - 0.61,
                top,
                brick,
            )
            atlas.walls(
                cx - 0.361,
                cx + 0.361,
                d * 0.46 - 0.702,
                d * 0.46 + 0.702,
                top - 0.097,
                top,
                light,
            )
            for k in (-1, 0, 1):
                y = d * 0.46 + k * 0.41
                atlas.walls(
                    cx - 0.14, cx + 0.14, y - 0.14, y + 0.14, top, top + 0.51, brick
                )
        n = p.lot.get("dormers", 0)
        for i in range(n):
            cx = x + p.w * (i + 0.5) / n
            dormer = (
                np.array(
                    [
                        [(cx + sign * 0.67) / w, 1 - (z + height) / h]
                        for sign, height in [
                            (-1, 0.50),
                            (1, 0.50),
                            (1, 1.98),
                            (-1, 1.98),
                        ]
                    ]
                )
                * atlas.front
            )
            atlas.walls(
                cx - 0.67, cx + 0.67, 0.918, 3.8, z + 0.5, z + 1.98, slate, dormer
            )
            atlas.walls(cx - 0.75, cx + 0.75, 0.814, 3.94, z + 1.91, z + 2.036, light)
    if manifest.get("quay"):
        from .harbour.distant import foreshore

        foreshore(atlas, w, [p.w for p in plans], getattr(plans[0], "canal", False))
    elif any(lot["mode"] == "public" for lot in manifest["lots"]):
        atlas.walls(0, w, -3.3, 0, -0.17, 0, (178, 167, 151))
        atlas.walls(0, w, -11, -3.3, -0.17, -0.125, (93, 92, 91))
        count = round(w / 14)
        y = -manifest.get("lamp_offset", 2.61)
        for k in range(count):
            x = w * (k + 0.5) / count
            atlas.walls(
                x - 0.082, x + 0.082, y - 0.082, y + 0.082, 0, 4.03, (46, 43, 38)
            )
            atlas.walls(
                x - 0.212, x + 0.212, y - 0.21, y + 0.21, 4.03, 4.61, (235, 205, 158)
            )
            atlas.walls(
                x - 0.321, x + 0.321, y - 0.321, y + 0.321, 4.61, 4.82, (46, 43, 38)
            )
    if key := manifest.get("public_space"):
        from .neighbourhood import coarse

        coarse(atlas, key, w)
    cv2.imwrite(str(directory / "facades.png"), atlas.image[:, :, ::-1])
    result = atlas.save(directory, source["asset"].get("copyright"))
    result.update(
        seconds=round(perf_counter() - start, 4),
        source=manifest["glb_sha256"],
        ppm=ppm,
        length=w,
        lots=manifest["lots"],
        family=manifest.get("family", "terrace"),
        **({"kit": manifest["kit"]} if manifest.get("kit") else {}),
        **({"quay": True} if manifest.get("quay") else {}),
        **fields(manifest),
    )
    atomic_write_json(directory / "far.json", result)
    print({k: v for k, v in result.items() if k != "lots"})
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--ppm", type=int, default=56)
    proxy(**vars(p.parse_args()))
