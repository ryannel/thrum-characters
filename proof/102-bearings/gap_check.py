"""Direct overlap between visible enamel and an open site in a second action."""

import argparse
from time import monotonic
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw
from ray_tracks import (
    mapping,
    STATES,
    CONTROL,
    anchors,
    reference,
    invert,
    apply,
    read,
    ORDER,
    RELATED,
)
from ray_sensitivity import maps
from ray_check import CACHE
from ray_plot import label, VIEWS, BG, MINT, AMBER, INK, MUTED, TITLES
from pose_seed import plates
from face_angles import observed
from cache100 import proof, valid, write, ROOT
from inspection.dense_match import sample
from inspection.aperture_conflict import classify, assess, distance
from inspection.records import Record, contract, signature
from correspond import REF
from target import SUBJECT

from inspection.plane import Plane
from inspection.projection import draw
from mouth import material_rows, label_mesh
from registered import performance

from correspond import BASE, checksum
from outline_run import calibration


def load_photos():
    for s in STATES[1:]:
        data = observed("angles", s)
        for t, g, stamp in plates(s):
            k = t.bearing
            if k not in ORDER:
                continue
            row = data[k]
            if t.source != row["sha"] or t.split != "fit":
                raise ValueError("Check exposure")
            site = np.rint(anchors(reference(k))[1]).astype(int)
            origin = site - [320, 190]
            v, u = np.indices((380, 640))
            pixels = np.c_[u.ravel(), v.ravel()] + origin
            raw = apply(invert(mapping(s, k)), pixels)
            image = cv2.remap(
                np.asarray(proof(row["key"])),
                raw.reshape(*v.shape, 2).astype("f"),
                None,
                cv2.INTER_LINEAR,
            )
            coords = t.plane.uv(apply(np.array(row["warp"]), raw))

            def m(zone, level):
                return (
                    sample(getattr(g[zone], level).astype("B"), coords) > 0.80
                ).reshape(v.shape)

            mask = m("upper_teeth", "likely")
            top = m("upper_teeth", "core")
            outside = (
                m("opening", "core")
                & ~m("lower_teeth", "possible")
                & ~m("tongue", "possible")
                & ~m("upper_teeth", "possible")
            )
            yield k, s, dict(
                inside=top,
                mask=mask,
                outside=outside,
                rgb=image,
                origin=origin,
                sensor=stamp,
                photo=t.source,
            )


def control_data(records):
    band = None
    cal = calibration("origin2")[1]["individual"]
    for s, pose in performance("contour3", STATES[1:], 2):
        if band is None:
            band = material_rows(pose)
        tag = CONTROL[STATES.index(s)]
        info = read(BASE / tag / "control.json")
        for k in ORDER:
            if (k, s) not in records:
                continue
            eye = records[k, s]
            h, w = eye["mask"].shape
            origin = eye["origin"]
            crop = Plane(origin + [(w - 1) / 2.0, (h - 1) / 2.0], 1.0, (w, h), 1.0)
            screen = draw(cal[k], crop, pose.action, pose.tri, pose.part)
            ids = label_mesh(screen, pose.tri, band)
            path = BASE / tag / (k + ".png")
            if (
                info["identity"]["asset"] != pose.sha
                or checksum(path) != info["frames"][k]
            ):
                raise ValueError("Check rig control")
            with Image.open(path) as im:
                rgb = np.asarray(im.convert("RGB"))
            yy, xx = np.indices((h, w))
            q = np.stack([xx, yy], 2) + origin
            image = cv2.remap(
                rgb, ((q + 0.5) * 0.5 - 0.5).astype("f"), None, cv2.INTER_LINEAR
            )

            def erode(m):
                return cv2.erode(m.astype("B"), np.ones((5, 5), "B")).astype(bool)

            mask = ids == 7
            yield k, s, dict(
                inside=erode(mask),
                mask=mask,
                outside=erode((ids == 4) | (ids == 5)),
                rgb=image,
                origin=origin,
                sensor=info["frames"][k],
                photo=pose.sha,
            )


def evidence(pic, blur=1.5, depth=5):
    return classify(
        pic["rgb"], pic["inside"], pic["mask"], pic["outside"], blur=blur, depth=depth
    )


def panel(first, second, k, s, base, air, result):
    im = Image.new("RGB", (1225, 493), BG)
    b = ImageDraw.Draw(im)
    label(
        b,
        (19, 12),
        "Upper teeth    /    "
        + VIEWS[k]
        + "    /    Smile and "
        + TITLES[STATES.index(s)],
        24,
        INK,
        True,
    )
    p = result["point"]
    center = np.array(p) if p else np.array([320, 190])
    use = base.solid & air.open
    size = np.array([387, 302])
    lo = np.minimum(np.maximum(0, center - size // 2), np.array(use.shape[::-1]) - size)
    box = tuple([*lo, *(lo + size)])
    for i, r in enumerate([first, second, second]):
        left = 18 + 398 * i
        here = (
            "Smile"
            if i == 0
            else TITLES[STATES.index(s)] if i == 1 else "Overlap at this view"
        )
        label(b, (left, 56), here, 19, INK, True)
        pic = r["rgb"].copy()
        if i == 2:
            pic = np.uint8(0.48 * pic)
            pic[air.open] = MINT
            pic[use] = AMBER
        piece = Image.fromarray(pic).crop(box)
        if p and i < 2:
            x, y = center - lo
            d = ImageDraw.Draw(piece)
            for sign in (-1, 1):
                for ink, w in ((BG, 4), (AMBER, 2)):
                    d.line((x + sign * 10, y, x + sign * 23, y), fill=ink, width=w)
                    d.line((x, y + sign * 10, x, y + sign * 23), fill=ink, width=w)
        im.paste(piece, (left, 88))
    label(b, (19, 402), "Open space below the edge", 18, MINT, True)
    label(b, (330, 402), "Also solid enamel in the smile", 18, AMBER, True)
    label(
        b,
        (19, 438),
        f"Overlap   {result['shared']:,} pixels      /      Interior margin   {result['margin']:.1f} px",
        20,
        INK,
        True,
    )
    label(
        b,
        (19, 466),
        "The two crosses mark the same registered position. Only exposed edges contribute. Unmarked areas may be unmeasured.",
        16,
        MUTED,
    )
    return im


def values(photo, rig, k, s):
    A = photo[k, "smile"]
    B = photo[k, s]
    base = evidence(A)
    air = evidence(B)
    x = evidence(rig[k, "smile"])
    y = evidence(rig[k, s])
    mask = np.zeros_like(x.solid)
    mask[25:] = x.solid[:-25]
    data = dict(
        capture=assess(base.solid, air.open),
        control=assess(x.solid, y.open),
        injected=assess(mask, y.open),
    )
    data["sensitivity"] = [
        assess(base.solid, evidence(B, blur, depth).open)
        for blur in (1.0, 1.5, 2.0)
        for depth in (4, 5, 7)
    ]
    data["reverse"] = assess(air.solid, base.open)
    return data, base, air


def inspect(out, photos, rig):
    cases = {}
    for k in ORDER:
        for s in RELATED:
            if (k, s) not in photos:
                continue
            labelname = s + "_" + k
            a, b = photos[k, "smile"], photos[k, s]
            if not np.array_equal(a["origin"], b["origin"]):
                raise ValueError("Check registration")
            item, base, air = values(photos, rig, k, s)
            pic = panel(a, b, k, s, base, air, item["capture"])
            pic.save(out / (labelname + ".jpg"), quality=97, subsampling=0)
            ctrl1, ctrl2 = rig[k, "smile"], rig[k, s]
            cp = panel(
                ctrl1, ctrl2, k, s, evidence(ctrl1), evidence(ctrl2), item["control"]
            )
            cp.save(out / (labelname + "_rig.jpg"), quality=97, subsampling=0)
            cases[k, s] = item
            print(
                k,
                s,
                [item[t]["margin"] for t in ("capture", "control", "injected")],
                round(min(v["margin"] for v in item["sensitivity"]), 1),
            )
    return cases


def motion(rows, photos):
    angles = sorted({k for k, s in rows if (k, s) in photos})
    info, cal = calibration("origin2")
    _, pose = next(performance("contour3", ["smile"], 1))
    for k in angles:
        start = photos[k, "smile"]
        cached = {}
        for s in RELATED:
            d = rows[k, s]
            if d["capture"]["point"] is None:
                continue
            y = evidence(photos[k, s])
            pt = d["capture"]["point"]
            cached[s] = (np.asarray(pt) + start["origin"], distance(y.open))
            d["pose"] = []
        if not cached:
            continue
        for desc, motion, quality in maps(pose, cal, (k,), cached):
            for s, (p, field) in cached.items():
                record = quality[k + "_" + s]
                q = apply(motion[k, s], p)
                margin = sample(field, (q - start["origin"])[None])[0]
                rows[k, s]["pose"].append(
                    dict(
                        settings=desc,
                        head=record,
                        move=(q - p).tolist(),
                        margin=float(margin) if np.isfinite(margin) else None,
                    )
                )
    return info


def report(rows, out, photos, info, label):
    here = Path(__file__)
    rules = contract(
        [
            here,
            here.with_name("ray_tracks.py"),
            here.with_name("ray_sensitivity.py"),
            ROOT / "pipeline/inspection/aperture_conflict.py",
            ROOT / "pipeline/inspection/rigid_drift.py",
        ]
    )
    log = Record(
        SUBJECT.stem.lower(),
        label,
        checksum(REF),
        "development",
        "enamel_motion",
        rules,
    )
    text = {}
    for (k, s), row in rows.items():
        name = s + "_" + k
        reads = {
            t: {key: photos[k, t][key] for key in ("sensor", "photo")}
            for t in ("smile", s)
        }
        key = log.case(
            s,
            k,
            dict(
                capture=reads,
                registration=checksum(REF),
                camera=signature(info["calibration"]),
            ),
            plate=name + ".jpg",
            detail=name + "_rig.jpg",
        )
        text[name] = row
        sensitivity = [v["margin"] for v in row["sensitivity"]]
        variants = row.get("pose", [])
        margins = [v["margin"] for v in variants if v["margin"] is not None]
        good = (
            bool(variants)
            and len(margins) == len(variants)
            and all(
                v["head"]["valid"]
                and v["head"]["ntrain"] >= 12
                and v["head"]["ntest"] >= 12
                and v["head"]["verified"] >= 0.7 * v["head"]["ntest"]
                and v["head"]["held"] <= 1.5
                for v in variants
            )
        )
        lower = min(margins, default=0.0)
        print(
            name, "sensitive", round(min(sensitivity), 2), "pose", round(lower, 2), good
        )
        conflict = (
            good
            and min(sensitivity) >= 4
            and lower >= 4
            and row["control"]["margin"] < 2
            and row["injected"]["margin"] >= 4
        )
        for tag in ("capture", "control", "injected"):
            item = row[tag]
            value = item["margin"]
            state = "weak" if item["cavity"] < 60 or item["enamel"] < 60 else "within"
            if tag == "capture":
                state = "excess" if conflict else "weak"
            if tag == "injected" and state != "weak":
                state = "detected" if value >= 4 else "failed"
            if tag == "control" and state != "weak" and value >= 2:
                state = "excess"
            err = value if tag != "injected" else max(0.0, 4.0 - value)
            log.add(
                key,
                "upper",
                "gap_" + tag,
                state,
                "px",
                error=err,
                tolerance=0.5,
                coverage=min(1.0, min(item["cavity"], item["enamel"]) / 60),
                details=dict(
                    **item,
                    robust_pose=good,
                    pose_margin=lower,
                    detector_margin=min(sensitivity),
                ),
            )
    write(out / "gaps.json", text)
    log.save(out, results=checksum(out / "gaps.json"))
    return any(row["status"] not in ("within", "detected") for row in log.rows.values())


def run(label, gate=False):
    started = monotonic()
    out = CACHE / valid(label)
    out.mkdir()
    photos = {(k, s): v for k, s, v in load_photos()}
    rig = {(k, s): v for k, s, v in control_data(photos)}
    rows = inspect(out, photos, rig)
    info = motion(rows, photos)
    failed = report(rows, out, photos, info, label)
    print(label, round(monotonic() - started, 2))
    if gate and failed:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
