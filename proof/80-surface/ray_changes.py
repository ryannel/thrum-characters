"""Count changed owners and correctness on actual stored meshes.

Complement the native score. A positive net number alone cannot certify
that the earlier good pixels were retained. No evaluation mask is fit.
"""

from argparse import ArgumentParser
import csv
from pathlib import Path
import numpy as np
from assessment import read, name, require, verify_mesh, CACHE_ROOT, sha
from surface_support import sensor
from trial_audit import in_comparison_frame, require_same
from clay.neutral_export import read as load
from depth.section import raster_camera
from raster import interp


def flags(data, mesh, count):
    c, mask, vd, vn, target, codes, audit = data
    v, t, n = mesh
    f, uv, z = raster_camera(
        c, np.float32(c.project(v)), t, *mask.shape[::-1], exterior_only=True
    )
    visible = f >= 0
    skin = visible & (f < count)
    limit = audit["rays"]["agreement"]["depth"]["tolerance"]
    cosine = np.cos(np.radians(audit["rays"]["angle10"]["tolerance"]))
    normal = np.zeros_like(visible)
    direction = np.float32(n @ c.R.T)
    for start in range(0, len(f), 128):
        r = slice(start, start + 128)
        use = visible[r] & vn[r]
        if not use.any():
            continue
        model = interp(direction, t, f[r][use], uv[r][use])
        ref = (codes[r][use].astype("f") - 127.5) / np.float32([-127.5, 127.5, 127.5])
        product = np.einsum("ij,ij->i", model, ref)
        normal[r][use] = product >= cosine * np.linalg.norm(
            model, axis=1
        ) * np.linalg.norm(ref, axis=1)
    depth = visible & vd & (np.abs(z - target) <= limit)
    return dict(
        hit=visible & mask,
        skin=skin & mask,
        spill=visible & ~mask,
        baseSpill=visible & ~skin & ~mask,
        depth=depth,
        normal=normal,
        together=skin & depth & normal,
    )


def count(before, after):
    if (
        set(before) != set(after)
        or not before
        or len({v.shape for v in [*before.values(), *after.values()]}) != 1
    ):
        raise ValueError("Cannot compare disjoint grids")
    out = {}
    for key, old in before.items():
        new = after[key]
        if old.dtype != np.bool_ or new.dtype != np.bool_:
            raise ValueError("Expected binary masks")
        out[key + "Before"] = int(old.sum())
        out[key + "After"] = int(new.sum())
        out[key + "Lost"] = int((old & ~new).sum())
        out[key + "Gained"] = int((new & ~old).sum())
    return out


def viewer_flags(data, mesh, count, card, audit, *, sample=None):
    """Repeat the inspector's position quantization and geometric normals.

    The independent GLB mode uses the stored vertices and vertex normals
    directly. The viewer path first represents positions in the front
    camera, then recomputes normals from triangles. Assert every coverage
    and agreement total against the corresponding saved native audit.
    """
    from inspect_pair import CODES, render
    from third import lens
    from depth.inspection import angle

    c, mask, vd, vn, target, codes, base = data
    for field in (
        "camera",
        "portrait",
        "source",
        "limits",
        "view",
        "depthCalibration",
        "depthDomain",
        "normalDomain",
    ):
        require(base[field] == audit[field], "Wrong sensor in saved audit")
    require(
        audit["export"] == card["key"]
        and audit["neutralGlb"] == card["neutralGlb"]
        and audit["exteriorOnly"],
        "Wrong GLB or visibility",
    )
    v, t, _ = mesh
    first = lens(audit["portrait"])
    q = first.project(v).astype("f")
    hit, z, _, direction = render(
        c,
        first,
        mask.shape[::-1],
        q,
        t,
        np.zeros((len(v), 3), "B"),
        geom=True,
        exterior_only=True,
    )
    rays = audit["rays"]
    visible = hit >= 0
    skin = visible & (hit < count)
    normal = (
        vn
        & visible
        & (
            angle(direction, (codes.astype("f") - 127.5) / CODES)
            <= rays["angle10"]["tolerance"]
        )
    )
    depth = (
        vd
        & visible
        & (np.abs(np.float32(z - target)) <= rays["agreement"]["depth"]["tolerance"])
    )
    out = dict(
        hit=visible & mask,
        skin=skin & mask,
        spill=visible & ~mask,
        baseSpill=visible & ~skin & ~mask,
        depth=depth,
        normal=normal,
        together=skin & depth & normal,
    )
    totals = dict(
        hit=rays["covered"],
        skin=rays["baseDisk"]["fitted"],
        spill=rays["spill"]["pixels"],
        baseSpill=rays["baseDisk"]["outside"],
        depth=rays["agreement"]["depth"]["agreeing"],
        normal=rays["angle10"]["agreeing"],
    )
    for k, target_count in totals.items():
        value = int(out[k].sum())
        require(
            value == target_count,
            f"Different {k} in {audit['view']}. Computed {value}, saved {target_count}",
        )
    if sample is not None:
        sample(data, card, audit, out, z, direction)
    return out


def measure(person, seed, first, second, *, viewer=False, sample=None):
    cache = CACHE_ROOT / "sheets" / name(person) / f"{seed}-clean"
    folders = [cache / name(tag) / "sculpt" for tag in [first, second]]
    _, a = verify_mesh(cache, folders[0], person, seed, 10)
    b = read(folders[1] / "card.json")
    require_same(a, in_comparison_frame(cache, a, b))
    meshes = []
    for path, card in zip(folders, (a, b)):
        file = path / "head.glb"
        require(sha(file) == card["neutralGlb"]["sha256"], "Wrong mesh digest")
        meshes.append((load(file), card["baseDisk"]["triangles"]))
    for key in a["used"]:
        data = sensor(cache, person, a, key, folders[0])
        if viewer:
            audits = [
                read(
                    cache
                    / ("audit-" + card["key"])
                    / "sculpt"
                    / ("native-" + key + ".json")
                )
                for card in (a, b)
            ]
            require(
                audits[0]["comparison"] == audits[1]["comparison"],
                "Unmatched evaluation revisions",
            )
            masks = [
                viewer_flags(data, *mesh, card, audit, sample=sample)
                for mesh, card, audit in zip(meshes, (a, b), audits)
            ]
        else:
            masks = [flags(data, *mesh) for mesh in meshes]
        yield dict(
            person=person,
            view=key,
            before=a["key"],
            after=b["key"],
            source=data[-1]["source"],
            mode="inspector" if viewer else "stored",
            domain=int(data[1].sum()),
            **count(*masks),
        )


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("case", type=name)
    cli.add_argument("before", type=name)
    cli.add_argument("after", type=name)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=137)
    cli.add_argument(
        "--viewer",
        action="store_true",
        help="Require trial_audit reports. Reproduce geometry and pixel counts of the native inspector.",
    )
    a = cli.parse_args()
    rows = []
    for r in measure(a.case, a.seed, a.before, a.after, viewer=a.viewer):
        print(
            r["view"],
            *[
                r[k]
                for k in (
                    "hitLost",
                    "hitGained",
                    "spillGained",
                    "spillLost",
                    "togetherLost",
                    "togetherGained",
                )
            ],
            flush=True,
        )
        rows.append(r)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
