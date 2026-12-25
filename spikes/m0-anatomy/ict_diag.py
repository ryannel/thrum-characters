"""Offline ICT audit. Run after prepare.py and ict_source.py.

Without flags, compare the pinned Light source to both fitted candidates at
bind, each transition's start, midpoint and end, and every sixth interior
frame. Use --stride 1 for the full 60 Hz native and projected tracks. Use
--reopened to measure Blender-evaluated streams after head_build.py instead.
"""
import argparse
from itertools import combinations_with_replacement
import json

import bpy  # noqa: F401  Registers mathutils.bvhtree.
from mathutils.bvhtree import BVHTree
import numpy as np
from scipy import sparse

import clay
from head_audit import overlap_length
from head_rig import HeadRig, JOINTS, PARENTS
from ict_fit import MARKS
from ict_oral import CHARTS, ROOT_LOOP, triangles
from ict_source import CACHE, LICENSE, REV, ROOT, SHA256, SOURCE, UPSTREAM, URL, WORK, digest, load
from study import Trial, aggregate, dump, reports, rigid, samples
from trial import ACTORS, INPUTS, OUT, jaw, neutral, pinned, with_eyes
from thrum_pipeline.verify import evaluate_deformation_gate


def provenance():
    if digest(SOURCE) != SHA256 or digest(UPSTREAM / "LICENSE") != LICENSE:
        raise ValueError("ICT source archive or notice failed verification")
    record = json.loads((WORK / "source.json").read_text())
    for name in ("CREDITS.md", "README.md"):
        if digest(UPSTREAM / name) != record["members"][name]:
            raise ValueError(f"{name} has changed")
    for path in INPUTS:
        pinned(path)
    return dict(
        provider="USC Institute for Creative Technologies", revision=REV, url=URL,
        rights=record["license"], copyright=record["credit"],
        notice=(UPSTREAM / "LICENSE").relative_to(ROOT), notice_sha256=LICENSE,
        archive=SOURCE.relative_to(ROOT), archive_sha256=SHA256, bytes=SOURCE.stat().st_size,
        cache_sha256=digest(CACHE), member_sha256=record["members"],
        shared_inputs={name:dict(
            sha256=sha, rights=("CC0-1.0, Blender Studio Human Base Meshes 1.4.1"
                               if name.endswith("human-base.blend")
                               else "Internal development study. See docs/provenance.md"))
                       for name, sha in INPUTS.items()},
        prepared={name:digest(OUT / "inputs" / f"{name}.npz") for name in (*ACTORS, "globe")},
    )


def topology(v, t, uv, polys=None):
    e = t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    unique, n = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    links = sparse.coo_matrix((np.ones(len(unique)), unique.T), shape=(len(v), len(v)))
    components = sparse.csgraph.connected_components(links, directed=False, return_labels=False)
    a, b, c = v[t].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b-a, c-a), axis=1)
    quads = 0 if polys is None else int((polys[:, 3] >= 0).sum())
    return dict(
        vertices=len(v), components=components, authored_quads=quads,
        authored_triangles=len(t)-2*quads, triangles=len(t),
        boundary_edges=(n == 1).sum(), edges_over_two_faces=(n > 2).sum(),
        distinct_uv_coordinates=len(np.unique(uv.reshape(-1, 2), axis=0)),
        uv_min=uv.min((0, 1)), uv_max=uv.max((0, 1)), min_double_area_mm2=area.min(),
        closed_signed_volume_mm3=(np.einsum("ij,ij->", a, np.cross(b, c))/6
                                  if np.all(n == 2) else None))


def surface_pairs(pos, tri, material, strict=True, moving=False):
    """Check all part pairs. Suppress shared native IDs along cuts.

    Raw counts include tangencies reported by Blender's BVH. The strict test
    additionally requires each triangle to straddle the other's plane by
    0.5 micrometre on both sides and an intersection interval exceeding one
    micrometre. A zero count cannot prove volume clearance.
    """
    trees = {k:BVHTree.FromPolygons(p.tolist(), tri[k].tolist(), all_triangles=True)
             for k, p in pos.items()}
    result = {}
    sockets = {}
    for a, b in combinations_with_replacement(pos, 2):
        if moving and a == b and a.startswith(("Eye", "Upper", "Lower")):
            # Their rigid self-pairs are calculated once on the bind geometry.
            continue
        socket = a[:5] == b[:5] and {a[5:], b[5:]} == {"Teeth", "Gums"}
        if strict and socket:
            continue
        ij = np.asarray(trees[a].overlap(trees[b]), int).reshape(-1, 2)
        if a == b:
            ij = ij[ij[:, 0] < ij[:, 1]]
        if not len(ij):
            continue
        ta, tb = tri[a][ij[:, 0]], tri[b][ij[:, 1]]
        ia = material[a][ta]
        ib = material[b][tb]
        keep = (ia[:, :, None] != ib[:, None, :]).all((1, 2))
        if strict and np.any(keep):
            def through(p, q):
                normal = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
                d = np.einsum("ijk,ik->ij", q-p[:, :1], normal)
                eps = np.linalg.norm(normal, axis=1)*.0005
                return (d.max(1) > eps) & (d.min(1) < -eps)
            p, q = pos[a][ta[keep]].astype(float), pos[b][tb[keep]].astype(float)
            touch = through(p, q) & through(q, p)
            if touch.any():
                touch[touch] = overlap_length(p[touch], q[touch]) > .001
            keep[keep] = touch
        if np.any(keep):
            (sockets if socket else result)[f"{a} / {b}"] = int(keep.sum())
    return dict(crossings=result, root_socket_pairs=sockets) if not strict else result


def chart_data(data):
    v, q = data["neutral"], data["polys"]
    p, t, material = {}, {}, {}
    for k, idx in CHARTS.items():
        native_tri = q[idx][triangles(q[idx])]
        ids = np.unique(native_tri)
        p[k], t[k], material[k] = v[ids], np.searchsorted(ids, native_tri), ids
    return p, t, material


def source_info(data):
    v, q = data["neutral"], data["polys"]
    split = triangles(q)
    p, t, material = chart_data(data)
    delta = dict(zip(data["names"], data["facs"], strict=True))["jawOpen"]
    a = v[material["LowerTeeth"]]
    b = a + delta[material["LowerTeeth"]]
    u, _, vt = np.linalg.svd((a-a.mean(0)).T @ (b-b.mean(0)))
    r = vt.T @ u.T
    posed = p["Body"] + .60 * delta[material["Body"]]
    gate = evaluate_deformation_gate(.001*p["Body"], .001*posed, t["Body"],
                                     region="face", stage="ict-source")
    paired = ("cheekSquint", "eyeBlink", "eyeLookDown", "mouthSmile", "mouthDimple",
              "mouthLowerDown", "mouthUpperUp", "mouthPress")
    active = [f"{k}_{side}" for k in paired for side in "LR"] + [
        "jawOpen", "mouthShrugUpper", "mouthShrugLower", "mouthPucker", "mouthFunnel", "mouthRollLower"]
    return dict(
        native=topology(v, q[split], data["uv"][data["uv_polys"][split]], q),
        native_tiles=(1001+np.unique(np.floor(data["uv"][:, 0]).astype(int))),
        source_uv_records=len(data["uv"]), source_identity_modes=len(data["pca"]),
        source_expression_names=data["names"], active_expression_names=sorted(active),
        source_landmarks=data["landmarks"], source_joints=0,
        source_jaw_degrees=np.degrees(np.arctan2(r[2, 1], r[1, 1])),
        source_contacts_in_retained_charts=surface_pairs(p, t, material, strict=False),
        source_strict_in_retained_charts=surface_pairs(p, t, material),
        source_jaw_60_percent_unmodified=dict(
            max_stretch=gate.max_stretch, min_stretch=gate.min_stretch,
            min_area_ratio=gate.min_area_ratio, min_normal_dot=gate.min_normal_dot,
            inverted_triangles=gate.inverted_triangles),
        retained_native_vertices=len(np.unique(np.concatenate(list(material.values())))),
        retained_native_polygons=sum(map(len, CHARTS.values())),
        charts_zero_based_half_open={k:[[int(g[0]), int(g[-1])+1] for g in
            np.split(v, np.flatnonzero(np.diff(v) != 1)+1)] for k, v in CHARTS.items()},
        omitted="Original polygons 21496 through 26383 inclusive, including native ocular accessories.",
        surgery=[
            "Separate both gum charts, tongue and floor. Bind duplicate native vertices identically.",
            "Fill the 36-edge sublingual opening with 72 harmonic quads and 55 new vertices.",
            "Add a 3.2 mm posterior reserve fold, then articulate the tongue in mandible space.",
            "Re-seat both arches by one similarity. Narrow 16 overlapping posterior crowns 3.5–5% in XY.",
            "Open the lower bind 1.15 source mm. Preserve each arch rigidly throughout the takes.",
            "Register native inner lining to the roots. Retain fitted lip tissue at its anterior edge.",
            "Decompose native jawOpen. Fit wet borders and add bilateral incisal support and contact.",
            "Fair the native AA and OO circumoral loops before crown support. Preserve all quad starts.",
            "Replace native ocular pieces with 24 mm single-shell CC0 eyes. No overlay.",
            "Pack source tiles 1001–1004 in a 2 by 2 atlas and reserve a strip for the new patch.",
        ], original_root_loop=ROOT_LOOP, fit_material_sites=MARKS)


def trial_info(tr):
    m = tr.model
    rig = HeadRig(tr)
    skin = {k:v for k, (v, _) in tr.parts.items()}
    tri = {k:t for k, (_, t) in tr.parts.items()}
    return dict(
        parts={k:dict(**topology(v, t, tr.uv[k], m.polys.get(k)),
                      influences=np.bincount((rig.weights[k] > 0).sum(axis=1), minlength=5))
               for k, (v, t) in tr.parts.items()},
        joints=JOINTS, parents=PARENTS, pivots_mm=rig.pivots, local_controls=list(rig.controls()),
        fit=m.fit, registration=m.registration, dental_scale=m.scale,
        seams={k:len(i) for k, (i, _) in tr.seams.items()},
        fixed_ff_crest=m.lower[7, [17, 19]], incisal_native_ids=[18150, 18074],
        wet_sites={k:len(m.contact(neutral(**{k:1.}))[0]) for k in ("blink", "seal")},
        neutral_bvh=surface_pairs(skin, tri, material_ids(tr), strict=False))


def material_ids(tr):
    return dict(tr.model.ids, **{k:np.arange(len(tr.parts[k][0]))+offset
                                 for k, offset in (("EyeLeft", 30000), ("EyeRight", 40000))})


def material_motion(tr, stream):
    """Follow named native vertices through the reopened performance."""
    m = tr.model
    body = stream.data["Body"]
    corners = [MARKS[k] for k in ("left_chelion", "right_chelion")]
    x, y = m.lid_sites
    gaps = np.linalg.norm(body[184:245, x]-body[184:245, y], axis=2)
    closed = np.flatnonzero(gaps.max(1) < .001)+184
    a, b = m.lower[7, 18], m.upper[7, 18]
    tip = m.native[m.ids["Tongue"], 1].argmin()
    blade = stream.data["Tongue"]
    curl = []
    for frame in range(245, 366):
        rotation, shift = jaw(stream.frames[frame]["score"], m.pivot)
        curl.append((blade[frame, tip]-shift) @ rotation - blade[0, tip])
    return dict(
        chelion_native_ids_left_right=corners,
        smile_displacement_left_right_mm=body[1, corners]-body[0, corners],
        blink_frames_all_wet_pairs_within_one_micron=closed,
        midline_lower_upper_native_ids=[a, b],
        vertical_lip_gap_mm={str(i):body[i, b, 2]-body[i, a, 2]
                             for i in (1, 31, 61, 62, 92, 122, 183, 245)},
        tongue_front_native_id=m.ids["Tongue"][tip],
        phrase_onset_jaw_local_tip_delta_mm=curl[0],
        phrase_max_jaw_local_tip_lift_mm=np.max(np.asarray(curl)[:, 2]))


def inventory(trials, reopened=False):
    data = load()
    result = dict(inputs=provenance(), source=source_info(data),
                  trials={k:trial_info(tr) for k, tr in trials.items()})
    if reopened:
        from playback import Playback
        for key in trials:
            stream = Playback("ict", key)
            result["trials"][key]["blender"] = dict(
                playback_sha256=digest(stream.folder / "playback.json"),
                mesh_sha256=digest(stream.folder / "mesh.npz"),
                material_motion=material_motion(trials[key], stream),
                parts=stream.info["parts"], samples=len(stream.frames))
    dump(WORK / "inventory.json", result)
    print("ICT source and trial inventory", WORK / "inventory.json", flush=True)


def optical(tr, pos, take):
    """First-hit coverage in a calibrated crop at ten samples per millimetre."""
    data = clay.assemble(tr.parts, pos)
    if take == 4:
        center = [0., 0., 0.]
        w, h = 1340, 390
        parts = ("EyeLeft", "EyeRight")
    else:
        center = tr.landmarks["stomion"] + [0., 0., -6.]
        w, h = 820, 540
        parts = ("Tongue", "UpperTeeth", "LowerTeeth", "UpperGums", "LowerGums", "OralFloor")
    out = {}
    for tag, (az, el) in clay.CAMERAS.items():
        _, ids, _, _ = clay.render(data, az, el, w=w, h=h, span=w/10., center=center,
                                    ids=True, samples=1)
        out[tag] = {k:int(np.sum(ids == data[-1].index(k)))/100. for k in parts}
    return out


def projected_slit(body, tri, origin, axes, hit_depth):
    """Vertical distance between projected skin edges through a first hit.

    Intersect skin triangles with the vertical plane of the pixel and discard
    the portion behind the visible insert. Work in double precision on the
    actual input coordinates so a raster sample need not imply a true gap.
    """
    q = (body.astype(float)-origin) @ axes.T
    x = q[tri, 0]
    relevant = np.flatnonzero((x.min(1) <= 0.) & (x.max(1) >= 0.))
    lower, upper = [], []
    for i in relevant:
        p = q[tri[i]]
        line = []
        for a, b in zip(p, np.roll(p, 1, axis=0)):
            if a[0] == 0.:
                line.append(a[1:])
            elif a[0]*b[0] < 0.:
                line.append(a[1:] - a[0]/(b[0]-a[0])*(b[1:]-a[1:]))
        visible = [a[0] for a in line if a[1] > hit_depth]
        if not visible:
            continue
        if len(visible) == 1 and len(line) == 2:
            a, b = line
            visible.append(a[0]+(hit_depth-a[1])/(b[1]-a[1])*(b[0]-a[0]))
        lo, hi = min(visible), max(visible)
        if lo <= 0. <= hi:
            return dict(projected_mm=0., covering_triangle=i)
        if hi < 0.:
            lower.append((hi, i))
        else:
            upper.append((lo, i))
    if not lower or not upper:
        return dict(projected_mm=None)
    a, below = max(lower)
    b, above = min(upper)
    return dict(projected_mm=b-a, lower_triangle=below, upper_triangle=above)


def grazing(tr):
    """A second independent raster grid for residual visibility at contact."""
    from playback import Playback
    stream = Playback("ict", tr.actor)
    angles = [(az, el) for az in (-79, -64, -45, -27, 0, 27, 45, 64, 79)
              for el in (-47, -26, 0, 26, 47)]
    result = dict(angles_deg=angles, pixels_per_mm=8, frames={})
    for frame in (122, 214):
        lids = frame == 214
        center = np.zeros(3) if lids else stream.landmarks["stomion"]+[0., 0., -6.]
        w, h = (1230, 620) if lids else (908, 700)
        keys = (("EyeLeft", "EyeRight") if lids else
                ("Tongue", "UpperTeeth", "LowerTeeth", "UpperGums", "LowerGums", "OralFloor"))
        scene = stream.scene(frame)
        skin = stream.pos(frame)["Body"]
        tri = stream.parts["Body"][1]
        solved = tr.solve(stream.frames[frame]["score"])["Body"]
        if np.linalg.norm(skin-solved, axis=1).max() > .005:
            raise ValueError(f"{tr.actor} frame {frame} does not match the current build")
        rays, count = [], 0
        for az, el in angles:
            _, ids, depth, _ = clay.render(scene, az, el, w=w, h=h, span=w/8.,
                                           center=center, ids=True, samples=1)
            axes = clay.view(az, el, 0)[:3].astype(float)
            mask = np.isin(ids, [stream.index[k] for k in keys])
            count += int(mask.sum())
            for i, j in np.argwhere(mask)[:4]:
                origin = center + ((j-.5*(w-1))*axes[0]+(.5*(h-1)-i)*axes[1])/8.
                rays.append(dict(az=az, el=el, row=i, column=j, part=stream.keys[ids[i, j]],
                                 before_bake=projected_slit(solved, tri, origin, axes, depth[i, j]),
                                 reopened=projected_slit(skin, tri, origin, axes, depth[i, j])))
        result["frames"][str(frame)] = dict(center_mm=center, size=[w, h], visible_pixels=count,
            wet_match_mm=stream.frames[frame]["wet_match_mm"], first_four_rays_per_view=rays)
        print(tr.actor, frame, "additional views", len(angles), "first hits", count, flush=True)
    dump(WORK / f"{tr.actor}-grazing.json", result)


def check(tr, stride, reopened):
    """Double-precision pre-projection reference and separate constrained result."""
    stage = "blender-evaluated" if reopened else "common-projection"
    if reopened:
        from playback import Playback
        playback = Playback("ict", tr.actor)
        for key, (v, t) in tr.parts.items():
            ref, indices = playback.parts[key]
            if not np.array_equal(indices, t) or not np.allclose(v, ref, rtol=0, atol=.0005):
                raise ValueError(f"{key} bind mismatch. Rebuild the ICT trial first.")
    tri = {k:t for k, (_, t) in tr.parts.items()}
    ids = material_ids(tr)
    m = tr.model
    lip = m.lower[7, [17, 19]]
    tips = np.searchsorted(ids["UpperTeeth"], [18150, 18074])
    frames, checks = [], {"native":[], stage:[]}
    for frame, take, t, c in samples(tr.actor):
        marked = t in (0., .5, 1.)
        if frame % stride and not marked:
            continue
        raw = with_eyes(m, c)
        result = playback.pos(frame) if reopened else tr.solve(c, raw)
        row = dict(frame=frame, take=take, t=t)
        if reopened and marked:
            # A matching neutral cannot distinguish earlier animation edits.
            # Check every part against a freshly evaluated pose at all keys.
            solved = tr.solve(c, raw)
            error = max(np.linalg.norm(solved[k]-result[k], axis=1).max() for k in solved)
            row["projected_to_reopened_peak_mm"] = error
            if error > .005:
                raise ValueError(f"{tr.actor} frame {frame} differs by {error:.6f} mm. Check the build.")
        for label, pos in (("native", raw), (stage, result)):
            report = list(reports(tr.parts, tr.groups, pos, label, rigid(c)))
            checks[label].extend(dict(frame=frame, **r) for r in report)
            metrics = tr.audit(c, pos)
            del metrics["marks_mm"]
            metrics["strict_crossings"] = surface_pairs(pos, tri, ids, moving=True)
            metrics["failed_regions"] = [f"{r['part']}/{r['region']}" for r in report if not r["passed"]]
            if c["ff"] >= .999999:
                metrics["paired_incisal_gap_mm"] = np.linalg.norm(
                    pos["UpperTeeth"][tips]-pos["Body"][lip], axis=1)
            if marked and take in (2, 3, 4, 5):
                metrics["visible_area_mm2"] = optical(tr, pos, take)
            row[label] = metrics
        frames.append(row)
        if t == 1.:
            print(tr.actor, stage, "take", take, "sampled", len(frames), flush=True)
    summary = {}
    for label, rows in checks.items():
        summary[label] = dict(
            gates=aggregate(rows),
            worst_by_part={k:aggregate([r for r in rows if r["part"] == k]) for k in tr.parts},
            frames_with_crossings=[r["frame"] for r in frames if r[label]["strict_crossings"]],
            max_mm={k:max((r[label][k] or 0.) for r in frames)
                    for k in ("rigid_mm", "seam_mm", "wet_match_mm")})
    dump(WORK / f"{tr.actor}-{stage}.json",
         dict(stride=stride, count=len(frames), summary=summary, frames=frames))
    print(tr.actor, stage, summary[stage]["gates"], summary[stage]["frames_with_crossings"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stride", type=int, default=6)
    parser.add_argument("--reopened", action="store_true")
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--grazing-only", action="store_true",
                        help="Check closed lips and lids on an additional 45-view Blender playback grid")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    trials = {key:Trial("ict", key) for key in ACTORS}
    if args.grazing_only:
        for trial in trials.values():
            grazing(trial)
    else:
        inventory(trials, args.reopened)
        if not args.inventory_only:
            for trial in trials.values():
                check(trial, args.stride, args.reopened)
