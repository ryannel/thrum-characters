"""Per-lot Blender compiler and offline street packager."""

import json
import os
import importlib.metadata
from pathlib import Path
from time import perf_counter
from math import pi
from dataclasses import replace
from ...receipts import atomic_write_json, sha256_file, sha256_bytes
from ...verify.glb_audit import parse_glb_chunks
from ..runtime import restore_tangents
from ..surfaces import generate
from .plan import plans
from .credits import attach, attribution, fields
from .geometry import Lot, install_palette
from .structure import enclosure
from .facade import exterior
from .streetscape import street
from .package import merge, stats


def fingerprint(obj):
    return sha256_bytes(json.dumps(obj, sort_keys=True, allow_nan=False).encode())


def code_digest(mode, family="terrace"):
    base = Path(__file__).parent
    files = [
        base.parent / name
        for name in ("master.py", "surfaces.py", "section.py", "runtime.py")
    ]
    files.extend(base / name for name in ["compile.py", "geometry.py", "plan.py"])
    if family == "harbour" and mode != "public":
        files.extend(
            base / "harbour" / f
            for f in (
                "plan.py",
                "architecture.py",
                "roof.py",
                "tiles.py",
                "canal.py",
                "gables.py",
                "georgian.py",
            )
        )
        files.append(base / "credits.py")
    elif family == "quay" and mode == "public":
        files.extend(base / "harbour" / f for f in ("quay.py", "tiles.py", "craft.py"))
        files.extend(base / f for f in ("streetscape.py", "pavement.py", "canopy.py"))
    elif mode == "public":
        files.extend(
            base / f
            for f in ("streetscape.py", "neighbourhood.py", "canopy.py", "pavement.py")
        )
    else:
        files.extend(
            base / name
            for name in [
                "timber.py" if family == "timber" else "structure.py",
                "facade.py",
                "shopfit.py",
                "credits.py",
            ]
        )
        if mode == "full":
            files.extend(base.glob("interior*.py"))
    return fingerprint(
        [importlib.metadata.version("bpy"), *[sha256_file(f) for f in sorted(files)]]
    )


def labels(s):
    """Use Blender's bundled typeface. Convert only the sign, retaining the individual letters."""
    import bpy

    bpy.ops.object.select_all(action="DESELECT")
    for key, text, origin, w, h, material, yaw in s.labels:
        curve = bpy.data.curves.new(key + "Type", "FONT")
        curve.align_x = "CENTER"
        curve.align_y = "CENTER"
        curve.space_character = 1.15
        curve.body = text
        curve.resolution_u = 4
        obj = bpy.data.objects.new(key + "Type", curve)
        bpy.data.collections[s.plan.id].objects.link(obj)
        obj.location = origin
        obj.data.materials.append(bpy.data.materials[material])
        bpy.context.view_layer.update()
        obj.scale = (
            min(w / obj.dimensions.x, h / obj.dimensions.y),
            h / obj.dimensions.y,
            1,
        )
        obj.rotation_euler.x = pi / 2
        obj.rotation_euler.z = yaw
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
    if s.labels:
        bpy.ops.object.convert(target="MESH")
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        bpy.ops.object.select_all(action="DESELECT")


def build_one(p, folder, maps, signature, road_length=None, materials=None, close_stock=False):
    from ..master import populate, save

    install_palette()
    s = Lot(p)
    if materials:
        from .detail.finish import Finish

        s.detail = Finish(materials, close_stock=close_stock)
    canopies = []
    if road_length and "quay" in p.lot:
        from .harbour.quay import foreshore

        trees = foreshore(s, road_length)
    elif road_length:
        street(s, road_length)
        if p.lot.get("public_space"):
            from .neighbourhood import fit

            from .pavement import dress as pavement

            canopies = fit(s, p.lot["public_space"], road_length)
            pavement(s, p.lot["public_space"]["market_seed"], road_length)
    elif p.lot.get("family") == "harbour":
        from .harbour.architecture import construct

        construct(s)
    elif p.lot.get("family") == "timber":
        from .timber import construct

        construct(s)
    else:
        exterior(s)
        enclosure(s)
        if p.mode == "full":
            from .interior import furnish

            furnish(s)
    if not road_length and p.lot.get("extras"):
        from .shopfit import dress

        dress(s)
    folder.mkdir(parents=True, exist_ok=True)
    populate(s, maps)
    if materials:
        from .detail.finish import dress as dress_rooms

        dress_rooms(s)
    if "quay" in p.lot:
        from .harbour.quay import finish as wet

        wet(folder, p)
        if trees:
            from .canopy import finish as foliage

            foliage(trees, folder)
    elif p.lot.get("family") == "harbour":
        from .harbour.roof import finish as clad

        clad(folder, p)
    if canopies:
        from .canopy import finish

        from .pavement import finish as asphalt

        finish(canopies, folder)
        asphalt(folder, p.lot["public_space"]["market_seed"])
    import bpy

    glass = bpy.data.materials["Glazing"].node_tree.nodes["Principled BSDF"]
    glass.inputs["Alpha"].default_value = 0.215
    if p.mode != "full":
        # These are sealed display wells, without a usable room behind the leaf.
        for name in s.doors:
            del bpy.data.objects[name]["swing_degrees"]
    bs = bpy.data.materials["Light"].node_tree.nodes["Principled BSDF"]
    bs.inputs["Emission Color"].default_value = (1, 0.72, 0.29, 1)
    bs.inputs["Emission Strength"].default_value = 0.87
    labels(s)
    if credit := p.lot.get("attribution"):
        bpy.context.scene["source_credit"] = credit
    if materials:
        from .detail.finish import repair_bevel_uv

        save(folder, 1.0, finish_uv=repair_bevel_uv)
    else:
        save(folder, 1.0)
    glb = folder / "building.glb"
    tangent = restore_tangents(glb)
    if credit:
        attach(glb, credit)
    info = stats(parse_glb_chunks(glb)[0])
    result = dict(
        key=signature,
        id=p.id,
        mode=p.mode,
        meters="X along street, Y away from kerb, Z up",
        design=p.lot,
        footprint=p.polygon if not road_length else None,
        levels=p.levels if not road_length else [],
        height=p.height if not road_length else None,
        windows=s.windows,
        lights=s.lights,
        doors=s.doors if p.mode == "full" else {},
        rooms=s.rooms,
        portals=s.openings,
        stairs=p.stairs if p.mode == "full" else [],
        glb_sha256=sha256_file(glb),
        blend_sha256=sha256_file(folder / "master.blend"),
        bytes=glb.stat().st_size,
        restored_tangents=tangent["restored_tangents"],
        **info,
    )
    if materials:
        from .detail.library import ITEMS

        result["furnishing"] = "detail"
        result["shelf_detail"]="close" if close_stock else "walk"
        result["material_library"] = sha256_file(materials / "ready.json")
        result["material_sources"] = ITEMS
    if p.lot.get("family") in ("timber", "harbour"):
        result["height"] = p.top
    if p.mode == "full" and p.through_shop:
        result["via_shop_m"] = p.shop_entry
        if p.side_lobby:
            result["side_lobby_m"] = p.side_lobby
    atomic_write_json(folder / "building.json", result)
    return result


def cache_hit(folder, key):
    info = folder / "building.json"
    if not info.exists():
        return None
    data = json.loads(info.read_text())
    if data["key"] != key:
        raise ValueError(f"Incorrect signature in {folder}")
    for name, file in (("glb", "building.glb"), ("blend", "master.blend")):
        path = folder / file
        if not path.is_file() or sha256_file(path) != data[name + "_sha256"]:
            raise ValueError(
                f"Modified or missing {path}. Preserve edits and use a new cache."
            )
    return data


def compile_row(
    measured,
    style,
    directory,
    full=(),
    cache=None,
    road=True,
    quay=False,
    materials=None,
    detail=(),
    close_stock=False,
):
    started = perf_counter()
    survey = json.loads(measured.read_text())
    family = survey.get("family", "terrace")
    enhanced = set(detail or (full if materials else ()))
    if materials or detail or close_stock:
        from .detail.library import validate

        if (
            not materials
            or not enhanced
            or family != "terrace"
            or not enhanced.issubset(full)
        ):
            raise ValueError(
                "Detail requires a prepared material library and furnished terrace addresses"
            )
        library = validate(materials)
        sources = Path(__file__).parent / "detail"
        finish_key = fingerprint(
            [
                library,
                [
                    (f.name, sha256_file(f))
                    for f in sorted(sources.glob("*.py"))
                    if f.name != "camera.py"
                ],
            ]
        )
    if quay and (not road or "public_space" in survey):
        raise ValueError("A quay takes the place of the public street kit")
    if family == "harbour":
        from .harbour.plan import plans as build_plans
    elif family == "timber":
        from .timber import plans as build_plans
    elif family == "terrace":
        build_plans = plans
    else:
        raise ValueError(f"Unknown street family {family}")
    lots = build_plans(survey, json.loads(style.read_text()), full)
    if credit := attribution(survey):
        for p in lots:
            p.lot["attribution"] = credit
    out = directory.resolve()
    out.mkdir(exist_ok=True, parents=True)
    cache = (cache or out / "lots").resolve()
    length = round(sum(p.w for p in lots), 3)
    if road:
        spec = dict(id="Road", length=length)
        if quay:
            spec["quay"] = [round(p.w, 3) for p in lots]
            if getattr(lots[0], "canal", False):
                spec["canal"] = True
        elif getattr(lots[0], "canal", False):
            from .streetscape import lamp_offset

            spec["lamp_offset"] = lamp_offset(max(p.lot["stoop"] for p in lots))
        if "public_space" in survey:
            from .neighbourhood import landscape

            landscape(survey["public_space"], length)
            spec["public_space"] = survey["public_space"]
        lots.append(replace(lots[0], mode="public", lot=spec))
    entries = []
    catalog = []
    maps = (
        cache / "maps" / sha256_file(Path(__file__).parent.parent / "surfaces.py")[:16]
    )
    maps_verified = False
    for p in lots:
        t = perf_counter()
        source = "quay" if p.mode == "public" and quay else family
        key = fingerprint([p.lot, p.mode, code_digest(p.mode, source)])
        rich = p.mode == "full" and p.id in enhanced
        if rich:
            key = fingerprint([key, finish_key, close_stock])
        folder = cache / p.id / (p.mode + "-" + key[:16])
        info = cache_hit(folder, key)
        hit = bool(info)
        if not hit:
            if not (maps / "complete.json").exists():
                generate(maps)
                atomic_write_json(
                    maps / "complete.json",
                    {f.name: sha256_file(f) for f in maps.glob("*.png")},
                )
            if not maps_verified:
                receipt = json.loads((maps / "complete.json").read_text())
                if not receipt or any(
                    sha256_file(maps / k) != v for k, v in receipt.items()
                ):
                    raise ValueError(
                        "Modified map library. Preserve edits and use a new cache."
                    )
                maps_verified = True
            info = build_one(
                p,
                folder,
                maps,
                key,
                length if p.mode == "public" else None,
                materials=materials if rich else None,
                close_stock=close_stock,
            )
        entries.append((folder / "building.glb", p.offset))
        record = dict(
            id=p.id,
            offset=p.offset,
            mode=p.mode,
            path=os.path.relpath(folder, out),
            cache_hit=hit,
            seconds=round(perf_counter() - t, 4),
            **{
                k: info[k]
                for k in ("key", "bytes", "triangles", "primitives", "glb_sha256")
            },
        )
        catalog.append(record)
        print(
            p.id,
            p.mode,
            record["seconds"],
            "cached" if hit else "compiled",
            record["triangles"],
            flush=True,
        )
    t = perf_counter()
    result = merge(entries, out / "street.glb")
    result.update(
        family=family,
        length=length,
        lots=catalog,
        survey=sha256_file(measured),
        art_direction=sha256_file(style),
        merge_seconds=round(perf_counter() - t, 4),
        seconds=round(perf_counter() - started, 4),
    )
    result.update(**fields(survey))
    if lots[0].lot.get("kit"):
        result["kit"] = lots[0].lot["kit"]
    if quay:
        result["quay"] = True
    if road and "lamp_offset" in spec:
        result["lamp_offset"] = spec["lamp_offset"]
    if "public_space" in survey and road:
        result["public_space"] = survey["public_space"]
    if credit:
        (out / "CREDIT.txt").write_text(credit + "\n", encoding="utf-8")
    atomic_write_json(out / "street.json", result)
    print({k: v for k, v in result.items() if k != "lots"})
    return result
