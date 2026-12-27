"""Build editable master, runtime and companion data offline."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from ..receipts import atomic_write_json, sha256_file
from .companion import companion
from .hall import build
from .surfaces import generate
from .runtime import restore_tangents


def compile_asset(source, output, lod=False):
    start = perf_counter()
    design = json.loads(source.read_text())
    import bpy  # noqa: F401 - provides mathutils for the section tessellator

    s = build(design)
    t = perf_counter()
    output = output.resolve()
    generate(output / "maps")
    package(s, output, source, False)
    if lod:
        package(build({**design, "furnished": False}), output / "lod1", source, True)
    print(
        f"Geometry and Blender startup {t - start:.2f}s, total {perf_counter() - start:.2f}s"
    )


def package(s, output, source, compact):
    output.mkdir(exist_ok=True, parents=True)
    from .master import populate, save

    populate(s, (output.parent if compact else output) / "maps")
    save(output, s.rise / s.a, compact)
    stats = restore_tangents(output / "building.glb")
    atomic_write_json(
        output / "building.json",
        dict(
            design=json.loads(source.read_text()),
            design_sha256=sha256_file(source),
            glb_sha256=sha256_file(output / "building.glb"),
            lod=int(compact),
            **companion(s),
            **stats,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--lod", action="store_true", help="Also emit a compact reloadable LOD"
    )
    args = parser.parse_args()
    compile_asset(args.design, args.output, args.lod)
