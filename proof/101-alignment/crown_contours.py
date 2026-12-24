"""Compare projected incisal supports from archived photos and known rigid controls.
No lens correction, ID update, deformation or external inference.
"""

from inspection.crown_support import (
    outline,
    distance,
    candidates,
    compare,
    votes,
    inside,
)
from plates import label, INK, BG, MINT, AMBER, MUTED
from collections import defaultdict
from pathlib import Path
from time import monotonic
from target import read, write
from cache100 import valid
from inspection.records import Record, contract, checksum
import inspection.crown_support
import inspection.silhouette_rays
from registered import registered, performance
from arch_control import render_test
from shared_camera import ORDER, head, evidence
from face_angles import observed
from tooth_address import readings, fingerprint
from harness.stage import invert, apply
from archive101 import CACHE
from PIL import Image, ImageDraw
import numpy as np
import cv2
import argparse

MODES = ("head_only", "bite_only", "held", "fit", "broad")
OPTIONS = (-2, -1, 1, 2)
BOUNDS = ("likely", "core", "possible")


def edges(d, channel):
    outside = np.ones(d["rgb"].shape[:2], dtype=bool)
    if "mask_opening" in d:
        outside = ~d["mask_lip_band"]
    lower = (
        distance(~d["mask_lower_teeth"], d["step"]) if "mask_lower_teeth" in d else None
    )
    clearance = distance(outside, d["step"])
    output = {}
    for i, number in enumerate(d["ids"]):
        if not number:
            continue
        if number in output:
            raise ValueError("Duplicate label")
        flags = []
        mark = d.get("internal", {}).get(int(number))
        if mark and mark["flag"]:
            flags.append("interior line")
        contour = outline(d[channel][i], d["affine"], clearance, flags, lower)
        if contour:
            output[int(number)] = contour
    return output


def cases(frames):
    for act in ("smile", "bite"):
        for k, side in (("left", 1), ("right", -1)):
            for v in ("front", "low") + (("right45",) if side < 0 else ()):
                a, b = act + "_" + k, act + "_" + v
                if a in frames and b in frames:
                    yield act, k, v, a, b, side


def read_fit(d, k, mode):
    if mode == "fit":
        return d["fit"]
    if mode == "held":
        return d["held"][k]["fit"]
    if mode == "broad":
        return d["trials"]["broad"]["fit"]
    return d["variants"][mode]


def measures(frames, lenses, pivot, bounds=BOUNDS):
    curves = {(k, t): edges(d, t) for k, d in frames.items() for t in bounds}
    results = {}
    for act, k, v, a, b, side in cases(frames):
        table = {}
        for mode in MODES:
            cam = lenses(mode, k)
            for bound in bounds:
                s = candidates(
                    curves[a, bound],
                    curves[b, bound],
                    {k: cam[k], v: cam[v]},
                    pivot,
                    [side * i for i in range(1, 5)],
                )
                table[mode + "_" + bound] = dict(
                    samples=s,
                    all={i: compare(s, i) for i in OPTIONS},
                    lip={i: compare(s, i, lip_only=True) for i in OPTIONS},
                    screened={i: compare(s, i, strict=True) for i in OPTIONS},
                )
        summary = {
            kind: {i: votes([r[kind][i] for r in table.values()]) for i in OPTIONS}
            for kind in ("all", "lip", "screened")
        }
        results[a + "_" + v] = dict(
            reference=a,
            other=b,
            view=k,
            target=v,
            action=act,
            trials=table,
            summary=summary,
        )
    return results


def overview(series):
    for name, row in series.items():

        def mark(x):
            if not x["measured"]:
                return "-"
            a, b = x["step"]["median"]
            return f"{x['step']['baseline']}/{x['measured']} {a:.2f} {b:.2f}"

        print(
            name,
            "|".join(
                " ".join(mark(x[i]) for i in OPTIONS) for x in row["summary"].values()
            ),
            flush=True,
        )


def photographs(src, skull, shots):
    outputs = {}
    for act in ("smile", "bite"):
        for k, r in observed(src["records"], act).items():
            name = act + "_" + k
            if name not in src["photos"]:
                continue
            s, g, parts = shots[name]
            ref = src["photos"][name]
            if (
                s.split != "fit"
                or fingerprint(parts) != ref["stamp"]
                or s.source != ref["source"]
                or r["sha"] != s.source
            ):
                raise ValueError("Check capture")
            base = skull[k]["tests"]
            reg = base["neutral" if act == "smile" else act]
            if not (base["neutral"]["reliable"] and reg["reliable"]):
                continue
            neck = np.vstack([invert(np.array(base["neutral"]["matrix"])), [0, 0, 1]])
            shift = (
                np.eye(3)
                if act == "smile"
                else np.vstack([np.asarray(reg["matrix"]), [0, 0, 1]])
            )
            m = s.plane
            ratio = m.step / m.pitch
            back = np.eye(3)
            back[:2, :2] *= ratio
            back[:2, 2] = m.center - 0.5 * (np.asarray(m.size) - 1) * ratio
            affine = (
                neck
                @ shift
                @ np.vstack([invert(np.array(r["warp"])), [0, 0, 1]])
                @ back
            )[:2]
            for d in ref["contacts"].values():
                if (
                    d["head"] is not None
                    and np.linalg.norm(apply(affine, np.asarray(d["xy"])) - d["head"])
                    > 1.0e-6
                ):
                    raise ValueError("Check registered observation")
            ids = np.asarray([ref["ordinal"].get(str(j), 0) for j in range(len(parts))])
            rows = {key: np.array([getattr(d, key) for d in parts]) for key in BOUNDS}
            estimates, rgb = registered(m, r["key"], np.array(r["warp"]))
            if not np.array_equal(s.rgb, rgb):
                raise ValueError("Check portrait")
            internal = {
                int(n): inside(rgb, rows["likely"][i], m.step, estimates)
                for i, n in enumerate(ids)
                if n
            }
            outputs[name] = dict(
                rgb=s.rgb,
                ids=ids,
                affine=affine,
                arch=np.array([p.arch for p in parts]),
                internal=internal,
                step=m.step,
                **rows,
                **{"mask_" + key: r.likely for key, r in g.items()},
            )
    return outputs


def known(pose, fit, cams, factor):
    layers, _, _ = render_test(pose, fit, cams, fit["teeth"]["errors"], factor)
    frames = {}
    anchor = np.mean(
        [fit["tracks"][j] for j in ("L1", "L2", "L3", "M", "R1", "R2", "R3")], axis=0
    )
    palette = np.uint8(
        [
            BG,
            (232, 233, 215),
            (161, 190, 204),
            (202, 158, 124),
            (127, 164, 170),
            (224, 187, 144),
            (112, 153, 181),
            (184, 151, 192),
        ]
    )
    for k, (ids, xy) in layers.items():
        origin = cams[k].project(anchor)[:2] - (np.array(ids.shape[::-1]) - 1.0) * (
            0.5 / factor
        )
        mat = np.column_stack([np.eye(2) / factor, origin])
        names = np.setdiff1d(np.unique(ids), 0)
        v = np.array([ids == a for a in names])
        rgb = palette[np.abs(ids)]
        frames["smile_" + k] = dict(
            ids=names,
            likely=v,
            affine=mat,
            rgb=rgb,
            step=1.0 / (factor * cams[k].focal),
        )
    return frames


def frame(image, xy, step, extent, size):
    cx, cy = xy
    w, h = np.divide(extent, step)
    origin = np.rint([cx - w * 0.5, cy - h * 0.5]).astype(int)
    dim = np.rint([w, h]).astype(int)
    tile = (
        Image.fromarray(image)
        .crop((*origin, *(origin + dim)))
        .resize(size, Image.Resampling.LANCZOS)
    )
    return tile, lambda p: (np.array(p) - origin + 0.5) * np.divide(size, dim) - 0.5


def ambiguity(path, src):
    selected = [
        (k, d, 1 if k.endswith("left") else -1)
        for k, d in sorted(src.items())
        if k.split("_")[1] in ("left", "right")
    ]
    board = Image.new("RGB", (1076, 118 + len(selected) * 194), BG)
    b = ImageDraw.Draw(board)
    label(b, (15, 10), "Where does the front pair divide?", 24, INK, True)
    for x, title in [
        (15, "Reference"),
        (345, "Detected outlines"),
        (686, "Line inside first region"),
    ]:
        label(b, (x, 54), title, 18, INK, True)
    for i, (name, d, n) in enumerate(selected):
        y = 86 + i * 194
        mask = d["likely"][np.flatnonzero(d["ids"] == n)[0]]
        v, u = np.where(mask)
        pt = [np.median(u) + n * 1.9 / d["step"], np.median(v)]
        a, convert = frame(d["rgb"], pt, d["step"], (20, 11.4), (319, 181))
        tag = name.replace("_", "   /   ").capitalize()
        board.paste(a, (15, y))
        label(b, (23, y + 5), tag, 16, BG, True)
        p = ImageDraw.Draw(a)
        for j in np.flatnonzero(d["arch"] == 5):
            color = MINT if d["ids"][j] else (166, 205, 252)
            for loop in cv2.findContours(
                d["likely"][j].astype("B"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )[0]:
                curve = list(map(tuple, convert(loop[:, 0])))
                p.line(curve + [curve[0]], fill=BG, width=3)
                p.line(curve + [curve[0]], fill=color, width=1)
        hit = d["internal"].get(n)
        if hit:
            flag = hit["flag"]
            if flag:
                px, py = convert([hit["x"], min(hit["y"])])
                _, end = convert([hit["x"], max(hit["y"])])
                p.line((px, py, px, end), fill=BG, width=5)
                p.line((px, py, px, end), fill=AMBER, width=3)
            label(
                b,
                (686, y + 12),
                "Review" if flag else "Below threshold",
                20,
                AMBER if flag else INK,
                True,
            )
            label(
                b, (686, y + 51), f"Contrast     {hit['contrast']:.1f} / 255", 17, INK
            )
            t = "    ".join(f"{r:+.1f}°" for r in hit["turns"])
            label(b, (686, y + 85), "Surface turn     " + t, 17, INK)
            label(
                b,
                (686, y + 125),
                (
                    "Both estimates suggest a recess"
                    if hit["both_positive"]
                    else "No confirmed recess"
                ),
                16,
                MUTED,
            )
        board.paste(a, (345, y))
    label(
        b,
        (15, board.height - 29),
        "Orange marks a possible internal seam. Pale blue is a separate sliver. Neither assigns identity.",
        16,
        MUTED,
    )
    board.save(path, quality=96, subsampling=0)


def panel(path, frames, entry, owner):
    ray = entry["trials"]["head_only_likely"]["samples"][0]
    board = Image.new("RGB", (1066, 578), BG)
    b = ImageDraw.Draw(board)
    title = (
        ("Reference" if owner == "photos" else "Known arch    /    " + owner)
        + "    /    "
        + entry["action"].capitalize()
    )
    label(b, (16, 10), title, 22, INK, True)
    label(b, (611, 14), "No flag", 16, MINT, True)
    label(b, (702, 14), "Check visibility or split", 16, AMBER, True)
    keys = [key for key, v in ray.items() if v is not None]
    for j, k in enumerate(("reference", "other")):
        d = frames[entry[k]]
        x = 15 + 522 * j
        marks = [ray[num]["marks"][j] for num in keys]
        if not marks:
            continue
        xy = np.array([o["xy"] for o in marks])
        center = 0.5 * (xy.min(0) + xy.max(0))
        center[1] -= 2.15 / d["step"]
        tile, convert = frame(d["rgb"], center, d["step"], (44, 17.4), (512, 202))
        p = ImageDraw.Draw(tile)
        for num, m in zip(keys, marks):
            px, py = convert(m["xy"])
            color = AMBER if m["weak"] else MINT
            p.line((px, py, px, py + 14), fill=BG, width=4)
            p.line((px, py, px, py + 14), fill=color, width=2)
            p.ellipse((px - 4, py - 4, px + 4, py + 4), outline=BG, fill=color, width=2)
            p.rounded_rectangle((px - 10, py + 14, px + 10, py + 36), radius=4, fill=BG)
            label(p, (px - 5, py + 14), str(abs(num)), 15, color, True)
        label(
            b,
            (x, 47),
            entry["view" if not j else "target"].capitalize().replace("45", " 45°"),
            18,
            INK,
            True,
        )
        board.paste(tile, (x, 78))
    label(b, (16, 296), "Change in height from one tooth to the next", 20, INK, True)
    label(b, (16, 334), "Offset in second view", 15, MUTED)
    label(b, (244, 334), "Original   /   alternative", 15, MUTED)
    label(b, (475, 334), "Original wins", 15, MUTED)
    label(b, (654, 334), "After checking lip", 15, MUTED)
    label(b, (867, 334), "All checks", 15, MUTED)
    for i, shift in enumerate(OPTIONS):
        y = 365 + i * 39
        shown = entry["summary"]["all"][shift]
        label(
            b,
            (16, y),
            f"{shift:+d} teeth" if abs(shift) > 1 else f"{shift:+d} tooth",
            16,
            INK,
        )
        if shown["measured"]:
            u, v = shown["step"]["median"]
            label(b, (244, y), f"{u:.2f}    /    {v:.2f} mm", 17, INK, True)
        for name, x in (("all", 475), ("lip", 654), ("screened", 867)):
            how = entry["summary"][name][shift]
            wins = how.get("step", {}).get("baseline")
            label(
                b,
                (x, y),
                (
                    "Too few edges"
                    if wins is None
                    else f"{wins} / {how['measured']} trials"
                ),
                16,
                MUTED if wins is None else (INK if wins == how["measured"] else AMBER),
            )
    b.line((16, 525, 1048, 525), fill=(59, 74, 87))
    label(
        b,
        (16, 538),
        "Median step error at nominal scale. Trials vary cameras and contours. They reuse the same images.",
        16,
        MUTED,
    )
    board.save(path, quality=96, subsampling=0)


def record(log, summary, book, owner):
    for name, row in summary.items():
        identity = [book["receipts"], row["reference"], row["other"]]
        image = owner + "_" + name + ".jpg"
        part = log.case(
            row["action"],
            row["view"] + "_" + row["target"],
            identity,
            plate=image,
            detail="ambiguity.jpg",
        )
        for level, table in row["summary"].items():
            for shift, reading in table.items():
                direction = ("near" if shift < 0 else "far") + str(abs(shift))
                for metric in ("absolute", "step"):
                    n = reading["measured"]
                    result = reading.get(metric)
                    status = (
                        "insufficient"
                        if not n
                        else (
                            "weak"
                            if n < reading["attempts"]
                            else ("check" if result["margin"][0] > 0 else "failed")
                        )
                    )
                    log.add(
                        part,
                        level + "_" + direction,
                        metric,
                        status,
                        "mm",
                        error=result["median"][0] if n else None,
                        coverage=n / reading["attempts"],
                        tolerance=0.16,
                        details=reading,
                    )


def run(
    tag,
    shared="cameraone4",
    level=1,
    factor=2,
    masters=("rimclean1", "teeth2"),
    gate=False,
):
    tick = monotonic()
    path = CACHE / valid(shared) / "shared.json"
    archived = read(path)
    book = evidence(**archived["inputs"])
    if (
        book["receipts"] != archived["receipts"]
        or level not in (1, 2)
        or factor not in (1, 2, 3)
    ):
        raise ValueError("Check upstream studies or precision")
    net = read(CACHE / valid(archived["inputs"]["network"]) / "network.json")
    cap = CACHE / valid(net["capture"]) / "capture.json"
    if checksum(cap) != net["source"] or read(cap)["split"] != "fit":
        raise ValueError("Development capture required")
    cfg, _, shots = readings(net["capture"])
    actors = {cfg["cases"][k]["info"]["actor"] for k in shots}
    if len(actors) != 1 or len(set(masters)) != len(masters) or "photos" in masters:
        raise ValueError("Check actors and controls")
    h = head(book, archived["focal"], archived["profile"])
    fit = archived["fit"]

    def lenses(mode, k):
        return h.scene.lenses(np.asarray(read_fit(archived, k, mode)["values"]))

    pivot = np.array(fit["tracks"]["M"])
    rules = contract(
        [
            Path(__file__),
            Path(inspection.crown_support.__file__),
            Path(inspection.silhouette_rays.__file__),
        ]
    )
    log = Record(actors.pop(), shared, checksum(path), "fit", "outlines", rules)
    photos = photographs(net, book["registration"], shots)
    out = CACHE / valid(tag)
    out.mkdir()
    ambiguity(out / "ambiguity.jpg", photos)
    data = dict(
        version=1,
        shared=checksum(path),
        inputs=book["receipts"],
        level=level,
        factor=factor,
        masters={},
        cues={k: d["internal"] for k, d in photos.items()},
        results={},
    )
    cameras = lenses("fit", "front")
    for owner in ("photos", *masters):
        if owner == "photos":
            frames = photos
            bounds = BOUNDS
        else:
            pose = next(performance(valid(owner), ["smile"], level))[1]
            data["masters"][owner] = pose.sha
            frames = known(pose, fit, cameras, factor)
            bounds = ("likely",)
        series = measures(frames, lenses, pivot, bounds)
        if not series:
            raise ValueError("Missing comparisons")
        print(owner, flush=True)
        overview(series)
        for name, row in series.items():
            panel(out / (owner + "_" + name + ".jpg"), frames, row, owner)
        data["results"][owner] = series
        if owner == "photos":
            record(log, series, book, owner)
    decisions = {
        k: inspection.crown_support.assess(rows) for k, rows in data["results"].items()
    }
    data["decisions"] = decisions
    hold = any(
        item["status"] != "supported"
        for actor in decisions.values()
        for case in actor.values()
        for item in case.values()
    )
    data["insufficient_or_disputed"] = hold
    write(out / "outlines.json", data)
    log.save(out, sha=checksum(out / "outlines.json"), insufficient_or_disputed=hold)
    print("Elapsed", round(monotonic() - tick, 2), flush=True)
    if gate and hold:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--shared", default="cameraone4")
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument("--factor", type=int, default=2)
    cli.add_argument("--masters", nargs="+", default=["rimclean1", "teeth2"])
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
