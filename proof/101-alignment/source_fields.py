"""Audit local contour support on the archived maps and a rigid mesh.

Measure every candidate boundary where the two adjacent surfaces are resolved.
Never alter a source or a material assignment to improve a result.
"""

import argparse
from collections import Counter
from pathlib import Path
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
import cv2
from archive101 import CACHE
from target import read, write, HOME, SUBJECT
from cache100 import verify, valid
from take100 import observation, arrays
from face_angles import observed
from registered import registered, performance
from tooth_address import readings, fingerprint
from seam_control import regions
from source_geometry import ACTS, ORDER
from inspection.field_support import scan, profile, supported, diagonal
import inspection.field_support
from inspection.crown_address import crown_ids
from inspection.measure import Reading, blur
from inspection.projection import draw
from inspection.records import Record, contract, checksum
from plates import label, clay, MINT, AMBER, INK, BG, MUTED


def phase(shot, row, readings):
    """Measure the raw map before resampling into review coordinates."""
    src = verify(row["key"])
    warp = np.array(row["warp"])
    pl = shot.plane
    scale = np.sqrt(np.linalg.det(warp[:, :2]))
    data = []
    with arrays(row["key"], "portrait", "pointmap") as mat:
        for i, k in enumerate(("pointmap", "pointmap_flip")):
            z = mat[k][:, :, 2]
            factor = np.divide(src["size"], z.shape[::-1])
            y, x = np.indices(z.shape)
            base = np.stack([x, y], axis=-1)
            raw = (base + 0.5) * factor - 0.5
            xy = raw @ warp[:, :2].T + warp[:, 2]
            near = (abs(xy - pl.center) * pl.pitch < np.array([27, 15])).all(axis=-1)
            mm = z * (-pl.pitch * factor[0] * scale / readings[i].pitch)
            data.append(diagonal(mm, near & (z > 0)))
    return data


def response(pair, maps, step, offset=0):
    p = scan(*pair, step)
    if p is not None:
        p[:, 0] += offset / step
    a = [profile(p, x, step) for x in maps]
    return dict(
        n=0 if p is None else len(p),
        lines=p.tolist() if p is not None else [],
        profiles=a,
        **{k: supported([d.get(k) for d in a]) for k in ("turn", "depth")},
    )


def pairs(s, scene, photo, pose, view, estimates):
    _, _, m = scene
    ids = crown_ids(pose)[view.hit]
    ids[view.hit < 0] = 0
    data = Reading(view.normal, view.depth, view.hit >= 0, s.plane.pitch)
    out = {}
    for j, d in photo["contacts"].items():
        if not d["eligible"]:
            continue
        real = [m[i].likely for i in d["segs"]]
        rigid = [ids == i for i in regions(d["code"])]
        if all(a.any() for a in rigid) and np.median(np.where(rigid[0])[1]) > np.median(
            np.where(rigid[1])[1]
        ):
            rigid = rigid[::-1]
        scores = dict(
            source=response(real, estimates, s.plane.step),
            control=response(rigid, [data], s.plane.step),
        )
        shifted = [response(real, estimates, s.plane.step, o) for o in [-1.28, 1.28]]
        for field in ("turn", "depth"):
            scores[field + "_offset"] = [r[field]["status"] for r in shifted]
        out[j] = scores
    return out


def values(m):
    return np.clip(128 + 125 * m.normal, 0, 255).astype("B")


def relief(m):
    # Display only. The test reads the unfiltered registered map.
    ok = m.valid if hasattr(m, "valid") else m.hit >= 0
    z = m.z if hasattr(m, "z") else m.depth
    residual = z - blur(z, ok, 12)
    return np.repeat(
        np.where(ok, np.clip(128 + residual * 60, 0, 255), 18).astype("B")[..., None],
        3,
        axis=-1,
    )


def figure(path, s, region, fields, control, rows, light):
    board = Image.new("RGB", (1370, 867), BG)
    b = ImageDraw.Draw(board)
    label(b, (12, 10), s.action.capitalize() + "    /    " + s.bearing, 23, INK, True)
    label(b, (464, 12), "Surface normals", 20, INK, True)
    label(b, (916, 12), "Depth relative to local mean", 20, INK, True)
    Y, X = np.where(region["opening"].likely)
    x, y = np.rint(np.clip([np.median(X), np.median(Y)], [228, 98], [372, 302])).astype(
        int
    )
    picture = np.asarray(clay(control, s.plane.step, light=light))
    for i, source in enumerate([*fields, control]):
        pos = 51 + i * 245
        msg = [
            "Original image",
            "Measured strips   /   normal support",
            "Reopened mesh",
        ][i]
        label(b, (12, pos), msg, 18, INK, True)
        msg = ["First estimate", "Mirror mapped back", "Rendered geometry"][i]
        rgb = picture if i == 2 else s.rgb
        if i == 1:
            tile = Image.fromarray(s.rgb.copy())
            pen = ImageDraw.Draw(tile)
            for record in rows.values():
                d = record["source"]
                if not d["lines"]:
                    continue
                points = [tuple(p) for p in d["lines"]]
                pen.line(points, fill=BG, width=5)
                pen.line(
                    points,
                    fill=MINT if d["turn"]["status"] == "localized" else AMBER,
                    width=2,
                )
            rgb = np.asarray(tile)
        row = [rgb, values(source), relief(source)]
        for col, tile in enumerate(row):
            cx = 12 + col * 452
            if col:
                label(b, (cx, pos), msg, 17, MUTED)
            cell = Image.fromarray(tile).crop((x - 228, y - 98, x + 228, y + 98))
            board.paste(
                cell.resize((442, 190), Image.Resampling.LANCZOS), (cx, pos + 32)
            )
    for i, k in enumerate(("source", "control")):
        result = []
        for a in ("turn", "depth"):
            counts = Counter(r[k][a]["status"] for r in rows.values())
            n = len(rows) - counts["insufficient"]
            result.append(f'{counts["localized"]}/{n}' if n else "—")
        text = (
            ("Photograph" if not i else "Mesh control")
            + "    /    Normal "
            + result[0]
            + "      Depth "
            + result[1]
            + "      "
            + str(len(rows))
            + " sites"
        )
        label(b, (12 + 674 * i, 795), text, 18, MINT if not i else INK, True)
    label(
        b,
        (12, 830),
        "Green passes both normal estimates. Orange is unresolved. Counts exclude strips without enough visible surface.",
        17,
        MUTED,
    )
    board.save(path, quality=96, subsampling=0)


def summary(report, stat):
    result = {}
    for k in ["source", "control"]:
        for attr in ("turn", "depth"):
            values = [
                t[k][attr] for case in report.values() for t in case["rows"].values()
            ]
            c = Counter(x["status"] for x in values)
            active = [x for x in values if "intensity" in x]
            data = dict(
                counts=dict(c),
                n=len(values),
                median=(
                    float(np.median([v["intensity"] for v in active]))
                    if active
                    else None
                ),
            )
            if k == "source":
                data["offset"] = dict(
                    Counter(
                        s
                        for case in report.values()
                        for t in case["rows"].values()
                        for s in t[attr + "_offset"]
                    )
                )
                if active:
                    data["median_signed_separation"] = float(
                        np.median([v["offsets"][0] - v["offsets"][1] for v in active])
                    )
            result[k + "_" + attr] = data
            print(stat, k, attr, data, flush=True)
    return result


def store(log, case, obs):
    for j, row in obs.items():
        for k, what in (("turn", "normal"), ("depth", "depth")):
            for series in ("source", "control"):
                v = row[series][k]
                active = v["status"] != "insufficient"
                log.add(
                    case,
                    "seam_" + j,
                    series + "_" + what,
                    (
                        "check"
                        if v["status"] == "localized"
                        else "failed" if active else "weak"
                    ),
                    "mm",
                    error=max(map(abs, v["offsets"])) if active else None,
                    tolerance=0.16,
                    coverage=int(active),
                    details=dict(
                        v,
                        units="mm nominal offsets. Intensity in degrees or mm",
                        observed=row["source"][k].get("intensity"),
                        mesh=row["control"][k].get("intensity"),
                    ),
                )


def run(tag, network="sourcegeo1", master="teeth2", level=1):
    if level not in (0, 1, 2):
        raise ValueError("Check level")
    tick = monotonic()
    path = CACHE / valid(network) / "network.json"
    net = read(path)
    if net["source"] != checksum(CACHE / valid(net["capture"]) / "capture.json"):
        raise ValueError("Changed capture")
    cfg, _, src = readings(net["capture"])
    if cfg["split"] != "fit" or net["outcomes"]["recorded"]["camera"] != checksum(
        HOME / valid(net["records"]) / "cameras.json"
    ):
        raise ValueError("Check split or lens")
    out = CACHE / valid(tag)
    out.mkdir()
    shots = {act: observed(net["records"], act) for act in ACTS}
    asset = checksum(HOME / valid(master) / SUBJECT.blend)
    rules = contract([Path(__file__), Path(inspection.field_support.__file__)])
    actors = {cfg["cases"][k]["info"]["actor"] for k in src}
    if len(actors) != 1:
        raise ValueError("Mixed actors")
    log = Record(
        actors.pop(), master + "_l" + str(level), asset, "fit", "support", rules
    )
    report = {}
    for act, pose in performance(master, ACTS, level):
        if pose.sha != asset:
            raise ValueError("Build changed")
        for bearing in ORDER:
            key = act + "_" + bearing
            if key not in net["photos"]:
                continue
            photo = net["photos"][key]
            s, g, m = src[key]
            if (
                photo["stamp"] != fingerprint(m)
                or s.split != "fit"
                or photo["source"] != s.source
            ):
                raise ValueError("Changed photo or material")
            row = shots[s.action][s.bearing]
            field_meta, _ = observation(row["key"], "portrait")
            estimates, rgb = registered(s.plane, row["key"], np.array(row["warp"]))
            if not np.array_equal(rgb, s.rgb):
                raise ValueError("Changed crop")
            grid = phase(s, row, estimates)
            view = draw(s.camera, s.plane, pose.action, pose.tri, pose.part)
            rows = pairs(s, src[key], photo, pose, view, estimates)
            title = key + ".jpg"
            figure(
                out / title,
                s,
                g,
                estimates,
                view,
                rows,
                42 if bearing in ("left", "low") else -42,
            )
            entry = log.case(
                act,
                bearing,
                [field_meta, photo, net["outcomes"]["recorded"]["camera"]],
                plate=title,
            )
            store(log, entry, rows)
            report[key] = dict(
                phase=grid, rows=rows, source=s.source, fields=field_meta
            )
    summary_by_action = {
        act: summary({x: y for x, y in report.items() if x.startswith(act + "_")}, act)
        for act in ACTS
    }
    scores = summary(report, "all")
    write(
        out / "profiles.json",
        dict(
            version=1,
            master=asset,
            network=checksum(path),
            level=level,
            summary=scores,
            actions=summary_by_action,
            cases=report,
        ),
    )
    log.save(out, summary=scores, sha=checksum(out / "profiles.json"))
    print("Elapsed", round(monotonic() - tick, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--network", default="sourcegeo1")
    cli.add_argument("--master", default="teeth2")
    cli.add_argument("--level", type=int, default=1)
    run(**vars(cli.parse_args()))
