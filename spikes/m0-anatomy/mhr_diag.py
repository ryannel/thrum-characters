"""MHR-specific source inventory and mechanical witnesses.

Run from the repository root after prepare.py. With no options this checks
every sixth frame plus the exact midpoints and ends, before and after the
common head solve. Use --stride 1 to audit every sample. These BVH tests check
surface crossings only. A matching seam is a shared boundary, not a clash.
"""

import argparse
from itertools import combinations
from zipfile import ZipFile

import numpy as np
from trial import ACTORS, INPUTS, neutral, with_eyes, gaze, pinned
from study import Trial, samples, dump
from mhr import facs
from mhr_assets import PINS, ROOT, LIB, OUT, RELEASE, LOD1, TEETH, TONGUE, check, source, digest
from mhr_mesh import isolate
from mhr_fit import SITES


def provenance():
    check()
    result = []
    for path, sha in PINS.items():
        row = dict(path=path.relative_to(ROOT), sha256=sha, bytes=path.stat().st_size)
        if path in (TEETH, TONGUE):
            row.update(
                licence="CC0-1.0",
                provider="MakeHuman system assets",
                source="https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html",
                notice="See source OBJ header and templates/LICENSE.ASSETS.md",
                changes="Fitted, separated into oral parts, skinned, triangulated",
            )
        else:
            row.update(
                licence="Apache-2.0",
                provider="Meta MHR v1.2.2",
                notice="workspace/m0-anatomy/upstream/MHR-LICENSE.txt",
            )
            if path.suffix == ".zip":
                row.update(source=RELEASE + path.name, changes="None")
            elif path.name == "mhr-index.json":
                row.update(source="Local MHR release manifest", changes="None")
            else:
                row.update(
                    source="mhr-assets-v1-" + ("lod0.zip" if path.name == "mhr.npz" else "common.zip"),
                    changes="Existing extraction. Local mhr.npz omits corrective_blendshapes.",
                )
        result.append(row)
    for name, sha in INPUTS.items():
        path = pinned(name)
        eye = path.name == "human-base.blend"
        result.append(
            dict(
                path=name,
                sha256=sha,
                bytes=path.stat().st_size,
                provider="Blender Studio Human Base Meshes 1.4.1" if eye else "Thrum development reference",
                licence="CC0-1.0" if eye else "Internal study only. See docs/provenance.md",
                changes="prepare.py extracts neutral targets and normalizes the portable eye",
            )
        )
    return result


def topology(v, t, uv):
    edges = t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    a, b, c = v[t].transpose(1, 0, 2)
    return dict(
        vertices=len(v),
        triangles=len(t),
        boundary_edges=(count == 1).sum(),
        nonmanifold_edges=(count > 2).sum(),
        distinct_uv=len(np.unique(uv.reshape(-1, 2), axis=0)),
        uv_min=uv.min((0, 1)),
        uv_max=uv.max((0, 1)),
        min_double_area_mm2=np.linalg.norm(np.cross(b - a, c - a), axis=1).min(),
        signed_volume_mm3=np.einsum("ij,ij->", a, np.cross(b, c)) / 6 if np.all(count == 2) else None,
    )


def source_info(lod):
    s = source(lod)
    zip_path = LOD1 if lod else LIB / "mhr-assets-v1-lod0.zip"
    with ZipFile(zip_path) as z, z.open(f"lod{lod}.npz") as raw, ZipFile(raw) as inner:
        with inner.open("corrective_blendshapes.npy") as fp:
            if np.lib.format.read_magic(fp) != (1, 0):
                raise ValueError("Unexpected basis format")
            shape, _, dtype = np.lib.format.read_array_header_1_0(fp)
    ids, t, w, _, native, neck, lip, eyes = isolate(lod)
    keep = s["skin_weights"] > 0
    weights = s["skin_weights"][ids]
    return dict(
        vertex_count=len(s["base_shape"]),
        triangles=len(s["faces"]),
        texcoords=len(s["texcoords"]),
        uv_faces=len(s["texcoord_faces"]),
        nonzero_influence_histogram=np.bincount(keep.sum(1)),
        weighted_joint_ids=np.unique(s["skin_indices"][keep]),
        head_weighted_joint_ids=np.unique(s["skin_indices"][ids][weights > 0]),
        corrective_blendshapes=shape,
        corrective_dtype=str(dtype),
        retained_native_vertices=len(ids),
        retained_native_triangles=len(t),
        native_vertices_with_jaw_weight=(w > 0).sum(),
        modified_boundary_sizes=dict(neck=len(neck), lip=len(lip), **{k: len(e) for k, e in eyes.items()}),
    )


def inventory(trials):
    with np.load(LIB / "rig.npz") as data:
        rig = dict(
            joint_names=data["joint_names"].tolist(),
            parents=data["joint_parents"],
            joints=len(data["joint_names"]),
            active_joints=data["active_joints"].sum(),
            limits=len(data["limit_min"]),
            parameter_count=len(data["parameter_names"]),
            pose_inputs=data["pose_parameters"].sum(),
            scale_inputs=data["scaling_parameters"].sum(),
            rigid_inputs=data["rigid_parameters"].sum(),
            sparse_mask=data["posedirs_sparse_mask"].shape,
            active_coefficients=data["posedirs_sparse_mask"].sum(),
        )
    info = dict(
        inputs=provenance(),
        rig=rig,
        lods={str(i): source_info(i) for i in (0, 1)},
        fit=dict(
            identity_modes=45,
            active_zero_based=list(range(20, 40)),
            material_sites=SITES,
            also_used="Wet centre interpolated from vertices 2743, 2744",
        ),
        expressions=dict(
            source_count=72,
            active_zero_based=np.flatnonzero(facs({k: 0.5 for k in neutral()})),
            source="https://github.com/facebookresearch/MHR/blob/v1.2.2/docs/face-expressions.md",
        ),
        applied_neural_pose_correctives=False,
        changes="Fitted MHR head cut, replaced mouth and lid closures, added linings and removable shoulder cap. "
        "Original jaw weights and UV corners retained on native triangles. Dental, tongue and eye inserts use separate source data.",
        prepared_inputs={
            f.name: digest(f)
            for f in [OUT.parent / "inputs" / f"{name}.npz" for name in (*ACTORS, "globe")]
        },
        trials={},
    )
    for key, tr in trials.items():
        m = tr.model
        info["trials"][key] = dict(
            parts={k: topology(*x, tr.uv[k]) for k, x in tr.parts.items()},
            fit_coefficients=m.identity,
            tmj_mm=m.pivot,
            globe_centres_mm=m.eyes,
            tongue_bind_centres_mm=m.insert.pivots,
            ff_sites=m.ff_sites,
            seal_constraints=len(m.lip_pairs),
            blink_constraints=sum(map(len, m.lid_pairs)),
            gum_bridge_seam_vertices={k: len(v[0]) for k, v in tr.seams.items()},
        )
    return info


def crossings(tr, p):
    import bpy  # noqa: F401  Registers mathutils.bvhtree.
    from mathutils.bvhtree import BVHTree

    trees = {
        k: BVHTree.FromPolygons(p[k].tolist(), t.tolist(), all_triangles=True)
        for k, (_, t) in tr.parts.items()
    }
    out = {}
    for a, b in combinations(trees, 2):
        # Exclude only the tooth-root sockets and exact matching bridge edges.
        if (a, b) in [("UpperTeeth", "UpperGums"), ("LowerTeeth", "LowerGums")]:
            continue
        if b == "OralFloor" and a.endswith("Gums"):
            continue
        count = len(trees[a].overlap(trees[b]))
        if count:
            out[a + " / " + b] = count
    for part in ("OralFloor", "Tongue"):
        t = tr.parts[part][1]
        h = np.asarray(trees[part].overlap(trees[part]), int).reshape(-1, 2)
        h = h[h[:, 0] < h[:, 1]]
        h = h[~(t[h[:, 0], :, None] == t[h[:, 1], None, :]).any((1, 2))]
        if len(h):
            out[part + " self"] = len(h)
    return out


def visibility(tr, p, c, kind):
    import clay

    m = tr.model
    scene = clay.assemble(tr.parts, p, m.eyes, gaze(c))
    start = len(m.native_triangles)
    end = start + 17 * sum(map(len, m.lid_rings.values()))
    report = {}
    for cam, (az, el) in clay.CAMERAS.items():
        w, h, span, ctr = (1200, 440, 120, [0, 0, 0]) if kind == "blink" else (820, 500, 82, m.wet)
        _, ids, _, hits = clay.render(scene, az, el, w=w, h=h, span=span, center=ctr, ids=True, samples=1)
        if kind == "blink":
            report[cam] = dict(
                globe_pixels=np.isin(ids, [scene[4].index(k) for k in m.eyes]).sum(),
                inner_lining_pixels=((hits >= start) & (hits < end)).sum(),
            )
        else:
            report[cam] = {
                k: (ids == i).sum() for i, k in enumerate(scene[4]) if i and not k.startswith("Eye")
            }
    return report


def audit(tr, stride, solved):
    m = tr.model
    rows = []
    for frame, take, t, c in samples(m.actor):
        if take and frame % stride and t not in (0.0, 0.5, 1.0):
            continue
        raw = with_eyes(m, c)
        stages = {"native": raw}
        if solved:
            stages["common_solve"] = tr.solve(c, raw)
        for stage, p in stages.items():
            row = dict(frame=frame, take=take, time=t, stage=stage, crossings=crossings(tr, p))
            mech = tr.audit(c, p)
            row.update({k: v for k, v in mech.items() if k.endswith("_mm") and k != "marks_mm"})
            if c["ff"] == 1:
                n = np.array([0.0, 1.0, 0.5])
                row["ff_signed_gap_mm"] = (
                    (p["UpperTeeth"] @ n).min() - p["Body"][m.ff_sites] @ n
                ) / np.linalg.norm(n)
            kind = {(1, 1.0): "AA", (2, 1.0): "seal", (3, 1.0): "FF", (4, 0.5): "blink", (5, 0.0): "L"}.get(
                (take, t)
            )
            if kind:
                row[kind] = visibility(tr, p, c, kind)
            if row["crossings"]:
                print(m.actor, m.lod, frame, stage, row["crossings"], flush=True)
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stride", type=int, default=6)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("Stride must be positive")
    trials = {f"{actor}-{lod}": Trial(f"mhr{lod}", actor) for actor in ACTORS for lod in (0, 1)}
    dump(OUT / "inventory.json", inventory(trials))
    if not args.inventory_only:
        for name, tr in trials.items():
            rows = audit(tr, args.stride, not args.native_only)
            print(
                name,
                len(rows),
                "samples",
                sum(bool(r["crossings"]) for r in rows),
                "with crossings",
                flush=True,
            )
            dump(OUT / f"{name}-contacts.json", rows)
