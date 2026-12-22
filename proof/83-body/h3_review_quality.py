"""Audit reloaded Orla GLBs in the saved cameras. No generation or solving.

A sampled lock protects past observations. It does not certify the new view.
Build byte-sized diagnostic overlays from the numeric fields, never from their
8-bit illustrative normal and depth previews. Stop production at the first
unresolved step. Historical trials always remain inspectable.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import re
import time

import cv2
import numpy as np

from h3_closure import (HOME, HERE, ROOT, Cache, Camera, read, read_build, read_mesh,
                        read_photo, digest, atomic, encode)
from h3_ordered import witness, guard
from h3_lock_audit import measured, preserve, saved_normals
import h3_review_detail
from depth.evaluate import residual
from depth.rays import face_geometry
from sculpt import checks

REPORTS = ROOT / ".cache/references82/review"
PIN = HERE / "orbit-quality.json"
DEPTH = (.001, .005, .020)
NORMAL = (5., 10., 25.)
WINDOWS = dict(head="head", hand0="hand", hand1="other hand", foot0="foot A", foot1="foot B",
               torso="")


def bins(values, limits):
    # Match depth.evaluate.summarize's float32 comparison at the boundaries.
    levels = np.zeros(values.shape, np.uint8)
    counts = []
    for threshold in limits:
        within = np.abs(values) <= threshold
        counts.append(int(within.sum()))
        levels += ~within
    return levels, counts


def classify(view, hit, z, normals, score):
    """0 background, 1 outside, 2 missing, 3 no field, 4+ packed error bins."""
    body = view.foreground
    shown = hit >= 0
    use = view.valid & shown
    if np.any(view.valid & ~body) or np.any(hit[use] >= len(normals)):
        raise ValueError("Invalid reference or triangle")
    data = np.zeros(body.shape, np.uint8)
    data[shown & ~body] = 1
    data[~shown & body] = 2
    data[shown & body & ~view.valid] = 3
    if (np.count_nonzero(data == 1) != score["outside"] or
            np.count_nonzero(data == 2) != score["missed"]):
        raise ValueError("Outline mismatch")
    dz = residual(view, hit, z)[use]
    cos = np.einsum("ij,ij->i", normals[hit[use]] @ view.camera.R.T, view.normal[use])
    angles = np.empty(cos.shape, "f")
    angles[:] = np.degrees(np.arccos(cos.clip(-1, 1)))
    if not np.isfinite(dz).all() or not np.isfinite(angles).all():
        raise ValueError("Non-finite measurement")
    d, depth = bins(dz, DEPTH)
    a, normal = bins(angles, NORMAL)
    data[use] = 4 + d + 4*a + 16*(dz < 0).astype(np.uint8)
    for field, counts, limits in [("depth", depth, DEPTH), ("angle", normal, NORMAL)]:
        metric = score[field]
        if (metric["valid"] != int(view.valid.sum()) or metric["covered"] != len(dz) or
                metric["tolerance"] != limits[-1] or metric["agreeing"] != counts[-1]):
            raise ValueError("Disagrees with the exported " + field + " report")
    return data, dict(depth=depth, normal=normal, valid=score["depth"]["valid"])


def inputs(row, pins):
    for i, f in enumerate(row["frames"]):
        job = f["job"]
        if row["inputs"][job] != pins[job]["image.png"]:
            raise ValueError("Wrong source")
        src = read_photo(job, pins, row["span"], f["name"],
                         factor=row["settings"].get("factor", 1) if i == 0 else 1)
        v = replace(src.view, camera=Camera(**f["camera"]))
        if any(f[k] != value for k, value in v.record().items()):
            raise ValueError("Original field or camera changed for " + v.name)
        yield v


def image_windows(report, row):
    """Reuse the independently framed reference crops, without resampling any fields."""
    studies = read_build(REPORTS.parent, report)["studies"]
    native, detail = (read_build(REPORTS.parent, studies[key])["frames"]
                      for key in ("orbitSelected", "orbitSelectedDetail"))
    result = {}
    for frame in row["frames"][:row["sequence"]["total"]]:
        name, job = frame["name"], frame["job"]
        photo = native[name]
        w, h = photo["size"]
        regions = {}
        for region, suffix in WINDOWS.items():
            obs = detail[name+" "+suffix] if suffix else photo
            x, y, width, height = obs["placement"]["nearNormal"]
            if (obs["source"] != row["inputs"][job] or obs["job"] != job
                    or obs["size"] != photo["size"] or obs["maps"] != photo["maps"]
                    or obs["placement"]["nearDepth"] != obs["placement"]["nearNormal"]
                    or not (0 <= x < x+width <= w and 0 <= y < y+height <= h)):
                raise ValueError("Mismatched reference window " + name)
            # Pixel centres inside the half-open native window.
            scale = np.array(frame["shape"][::-1]) / [w, h]
            box = np.array([[x, y], [x+width, y+height]])
            regions[region] = np.ceil(box*scale - .5).astype(int).ravel().tolist()
        result[name] = regions
    return result


def window_counts(data, valid, box):
    """Use the same denominator as the whole-view score. A missing hit still counts."""
    x, y, right, bottom = box
    target = valid[y:bottom, x:right]
    crop = data[y:bottom, x:right]
    seen = crop[target]
    bits = seen[seen >= 4] - 4
    if np.any((seen < 4) & (seen != 2)):
        raise ValueError("Unclassified target ray")
    return dict(box=box, valid=len(seen), missed=len(seen)-len(bits),
                depth=[int(((bits & 3) <= i).sum()) for i in range(3)],
                normal=[int((((bits >> 2) & 3) <= i).sum()) for i in range(3)])


def chain(keys):
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Missing or repeated export")
    rows = [read_build(HOME, token) for token in keys]
    if not len(keys) <= rows[0]["sequence"]["total"] <= len(rows[0]["frames"]):
        raise ValueError("Invalid prefix length")
    for i, row in enumerate(rows):
        if (row["sequence"]["index"] != i+1 or
                row["sequence"]["total"] != rows[0]["sequence"]["total"] or
                row["sequence"]["family"] != rows[0]["sequence"]["family"] or
                row["parent"] != (keys[i-1] if i else None) or
                row["inputs"] != rows[0]["inputs"] or
                row["frames"] != [dict(f, used=k <= i) for k, f in enumerate(rows[0]["frames"])]):
            raise ValueError("The order, source or camera changed")
    return rows


def prefix(last):
    """A first hollow or intermediate export can be checked before its successor exists."""
    keys = []
    while last is not None:
        if not re.fullmatch("[a-f0-9]{64}", last) or last in keys:
            raise ValueError("Invalid parent")
        keys.append(last)
        last = read_build(HOME, last)["parent"]
    return chain(keys[::-1])


def manifest(report, run):
    if not re.fullmatch("[a-f0-9]{64}", report):
        raise ValueError("Expected a published report hash")
    path = REPORTS / (report + ".json")
    if digest(path) != report:
        raise ValueError("Changed report")
    case = read(path)["locks"]["cases"][run]
    builds = case["trial"]["builds"]
    if (not builds or builds != [row["build"] for row in case["scores"]] or
            builds != [row["build"] for row in case["proof"]["steps"]] or
            any(t["stable"] != t["before"] for t in case["proof"]["steps"])):
        raise ValueError("Missing or unverified order")
    rows = chain(builds)
    if rows[0]["sequence"]["total"] != len(rows):
        raise ValueError("Incomplete published sequence")
    return builds, rows


def review_state(rows):
    """Distinguish a perfect preservation audit from a perfect incoming fit.

    The historical 20 mm and 25 degree scores locate gross errors. Even a
    clean score there cannot pass as an exact field match. Do not round
    percentages when deciding where to stop.
    """
    if not rows:
        raise ValueError("Missing stages")
    for i, row in enumerate(rows):
        name = row["frames"][i]["name"]
        score = row["stats"]["views"][name]
        faults = dict(missing=score["missed"], outside=score["outside"])
        for k in ("depth", "angle"):
            metric = score[k]
            if (not metric.get("valid") or
                    not 0 <= metric["agreeing"] <= metric["covered"] <= metric["valid"]):
                raise ValueError("No verifiable " + k + " data")
            faults[k] = metric["valid"] - metric["agreeing"]
        if any(faults.values()):
            return dict(step=i+1, view=name, state="needs-work", **faults)
        worst = [score[k]["worstObserved"] for k in ("depth", "angle")]
        if not all(np.isfinite(v) and v >= 0 for v in worst):
            raise ValueError("Missing worst residual")
        if any(worst):
            return dict(step=i+1, view=name, state="residual", maxMm=1000*worst[0],
                        maxDegrees=worst[1])
    return dict(state="exact", steps=len(rows))


def locked_maps(review, keys, rows):
    """The same old hits and empty rays must still yield exactly the same errors."""
    for i, (token, row) in enumerate(zip(keys, rows, strict=True)):
        for j, earlier in enumerate(keys[:i]):
            name = row["frames"][j]["name"]
            for fields in (review["steps"], review["windows"]):
                if fields[token][name] != fields[earlier][name]:
                    raise ValueError(f"{name} errors changed at step {i+1}")


def gate(rows):
    """Check incoming GLBs in order. Never read a future photo to accept a prefix."""
    views = inputs(rows[0], read(HERE / "h3-turns.json")["files"])
    previous = axes = locked = None
    anchors = np.empty(0, bool)
    for i, row in enumerate(rows):
        view = next(views)
        mesh = read_mesh(HOME, row)
        score = checks.measure(mesh, [view], DEPTH[-1], NORMAL[-1])[view.name]
        if score != row["stats"]["views"][view.name]:
            raise ValueError("Reloaded export changed at " + view.name)
        status = review_state(rows[:i+1])
        if status["state"] != "exact":
            return status
        now = witness(mesh, row["frames"][:i+1])
        normals = saved_normals(HOME/"review"/row["glb"], len(mesh.xyz))
        if previous is not None:
            guard(locked, now)
            preserve(mesh, normals, previous, axes, anchors)
        used = measured(mesh, row["frames"][i])
        used[:len(anchors)] |= anchors
        previous, axes, locked, anchors = mesh, normals, now, used
    return review_state(rows)


def build(report, run, keys, rows):
    cache = Cache(HOME, False)
    start = time.monotonic()
    views = list(inputs(rows[0], read(HERE / "h3-turns.json")["files"]))
    regions = image_windows(report, rows[0])
    index = read_build(REPORTS.parent, report)["studies"]["orbitSelectedDetail"]
    detail = read_build(REPORTS.parent, index)["frames"]
    comparisons = {}
    windows = {}
    review = dict(schema=1, report=report, run=run, depthMm=[round(n*1000) for n in DEPTH],
                  normalDeg=list(NORMAL), steps={}, first=review_state(rows))
    for k, (token, row) in enumerate(zip(keys, rows, strict=True)):
        mesh = read_mesh(HOME, row)
        normals, _ = face_geometry(mesh.xyz, mesh.faces)
        stage = {}
        windows[token] = {}
        for v in views:
            hit, _, z = v.render(mesh.xyz, mesh.faces)
            data, counts = classify(v, hit, z, normals, row["stats"]["views"][v.name])
            ok, png = cv2.imencode(".png", data, [cv2.IMWRITE_PNG_COMPRESSION, 6])
            if not ok:
                raise ValueError("PNG encoding failed")
            stage[v.name] = dict(counts, image=cache.blob(png.tobytes(), "png"))
            if v.name in regions:
                windows[token][v.name] = {k: window_counts(data, v.valid, box)
                                          for k, box in regions[v.name].items()}
        review["steps"][token] = stage
        comparisons[token] = h3_review_detail.audit(cache, row["frames"][k], mesh, detail)
        print(k+1, views[k].name, stage[views[k].name], round(time.monotonic()-start, 1), flush=True)
    # Keep shared links to the original whole-frame audit replayable.
    cache.blob(encode(review), "json")
    review["windows"] = windows
    locked_maps(review, keys, rows)
    cache.blob(encode(review), "json")
    name = cache.blob(encode(dict(review, detail=comparisons)), "json")
    return dict(schema=1, report=report, run=run, quality=Path(name).stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", default=read(HERE / "orbit-locks.json")["report"])
    parser.add_argument("--run", default="ten")
    parser.add_argument("--prefix", metavar="BUILD", help="With --gate, end at this saved export")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true", help="Restore the pinned diagnostic overlays")
    mode.add_argument("--candidate", action="store_true", help="Write a private proposal for a new report")
    mode.add_argument("--check", action="store_true", help="Check all saved overlay hashes")
    mode.add_argument("--gate", action="store_true", help="Fail at the first unresolved production step")
    args = parser.parse_args()
    if args.prefix is not None:
        if not args.gate:
            parser.error("--prefix requires --gate")
        rows = prefix(args.prefix)
    else:
        keys, rows = manifest(args.report, args.run)
    status = gate(rows) if args.gate else review_state(rows)
    print("Incoming view audit", status, flush=True)
    if args.gate:
        if status["state"] != "exact":
            raise SystemExit(1)
        print("Exact sampled fit. Check likeness and visibility before approval.")
        return
    if args.build or args.candidate:
        result = build(args.report, args.run, keys, rows)
        if args.candidate:
            path = ROOT / ".cache/body83/sequence/review/orbit-quality.json"
            atomic(path, encode(result))
            print("Private candidate", path, result)
        elif result != read(PIN):
            raise ValueError("Diagnostics disagree with pinned report")
    elif args.check:
        pin = read(PIN)
        if pin["report"] != args.report or pin["run"] != args.run:
            raise ValueError("Wrong diagnostic set")
        result = read_build(HOME, pin["quality"])
        if (result["schema"] != 1 or result["report"] != args.report or result["run"] != args.run
                or result["first"] != status or set(result["steps"]) != set(keys)):
            raise ValueError("Review differs from the selected sequence")
        locked_maps(result, keys, rows)
        def verify_image(file):
            if not re.fullmatch("[a-f0-9]{64}\\.png", file) or digest(HOME/"review"/file) != file[:-4]:
                raise ValueError("Wrong diagnostic image")
        count = detail = 0
        for key, row in zip(keys, rows, strict=True):
            for f in row["frames"]:
                verify_image(result["steps"][key][f["name"]]["image"])
                count += 1
            for region in h3_review_detail.REGIONS:
                verify_image(result["detail"][key][region]["image"])
                detail += 1
        print(count, "verified error maps and", detail, "crop comparisons")


if __name__ == "__main__":
    main()
