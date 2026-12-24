"""Audit visible expression lines against geometry on a reopened asset.

The original and mirrored estimator inputs share the same photograph.
Only the photographs set the crop, sample axes and candidate line centres.
"""

import argparse
from dataclasses import dataclass
from time import monotonic
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import cv2
from archive101 import CACHE
from target import read, HOME, SUBJECT
from cache100 import verify, valid, ROOT
from plates import label, clay, INK, MUTED, BG
from windows import crop, AREAS
from inspection.records import Record, contract, signature
from inspection.creases import peaks, compared, shape_check, compatibility
from inspection.measure import Reading
from inspection.projection import draw
from registered import registered, observed, recorded


def zone(tags, region, shape, step):
    y, x = np.indices(shape)
    grid = np.stack([x, y], 2)
    if region.endswith("_eye"):
        side = region.startswith("right")
        a, b = (33, 133) if side else (263, 362)
        direction = tags[a] - tags[b]
        if np.linalg.norm(direction) * step < 7.0:
            return np.zeros(shape, bool)
        direction /= np.linalg.norm(direction)
        xy = (grid - tags[a]) * step
        u = xy @ direction
        down = xy[:, :, 1]
        return (u > 0.85) & (down > -12) & (down < 13) & (np.hypot(u, down) < 18.0)
    if region == "forehead":
        u, v = np.moveaxis((grid - tags[9]) * step, -1, 0)
        return (np.abs(u) < 43.0) & (v < -4.0) & (v > -34.0)
    if region.endswith("_fold"):
        side = region.startswith("right")
        a = 61 if side else 291
        u, v = np.moveaxis((grid - tags[a]) * step, -1, 0)
        u *= -1.0 if side else 1.0
        return (u > 3.0) & (u < 22.0) & (v > -16.0) & (v < 18.0)
    raise ValueError("Check skin zone")


def patch(cam, plane, v, t, r):
    xy = plane.clip(cam.project(v))[:, :2]
    near = np.all((xy >= -24) & (xy < np.array(plane.size) + 24), axis=1)
    sub = np.any(near[t], axis=1)
    idx, tri = np.unique(t[sub], return_inverse=True)
    tri = tri.reshape(-1, 3)
    screen = draw(cam, plane, v[idx], tri, r[sub])
    return idx, tri, screen


def rayframe(fr):
    return Reading(
        fr.normal, fr.depth, (fr.part == 1) & (fr.normal[:, :, 2] > 0.26), 1.0
    )


@dataclass
class SkinPatch:
    ids: np.ndarray
    tri: np.ndarray
    step: float
    plane: object
    marks: np.ndarray
    active: np.ndarray
    source: np.ndarray
    photo: np.ndarray
    base: object
    frame: object
    points: np.ndarray
    readings: list
    report: dict


def measure(row, cam, region, px, x, posed):
    if "marks" not in row or "neutral" not in row:
        raise ValueError("No visible anchor landmarks")
    plane = crop(row, region, px)
    a, im = registered(plane, row["ref"], np.eye(2, 3))
    b, photo = registered(plane, row["key"], np.asarray(row["warp"]))
    tags = plane.uv(np.asarray(row["neutral"]))
    mask = zone(tags, region, photo.shape[:2], plane.step)
    active = plane.uv(np.asarray(row["marks"]))
    if region.endswith("_fold"):
        mask &= zone(active, region, photo.shape[:2], plane.step)
    pts = peaks(photo, plane.step, mask)
    _, _, base = patch(cam, plane, x.neutral + x.seam, x.tri, x.r)
    ids, tri, fr = patch(cam, plane, posed + x.seam, x.tri, x.r)
    plates = [*zip(a, b), (rayframe(base), rayframe(fr))]
    report = compared(plates, plane.step, pts)
    return SkinPatch(
        ids,
        tri,
        plane.step,
        plane,
        tags,
        active,
        im,
        photo,
        base,
        fr,
        pts,
        plates,
        report,
    )


def fixture(name, master, level, actions, views):
    from fixtures import reopen, command, pose, camera, DEV
    from types import SimpleNamespace

    folder = CACHE / valid(name)
    data = read(folder / (("input" if master == "stock" else valid(master)) + ".json"))
    if data["actor"] not in DEV and not (folder / "frozen.json").is_file():
        raise ValueError("Check fixture lock")
    body, keys, rest, t, r = reopen(folder, master, data, level)
    ix, tri = np.unique(t, return_inverse=True)
    colors = np.array([1, 2, 3, 4, 5, 7, 8], dtype="u1")[r]
    x = SimpleNamespace(
        neutral=rest[ix], seam=np.zeros(3), tri=tri.reshape(-1, 3), r=colors
    )

    def movie():
        for k in actions:
            controls = command(data, k, master)
            p = pose(keys, controls)[ix]
            for angle in views or ["front", "turn"]:
                c = data["records"][angle]
                row = c["series"][k]
                if (
                    verify(row["ref"])["sha"] != row["parent"]
                    or verify(row["key"])["sha"] != row["sha"]
                ):
                    raise ValueError("Changed source")
                yield k, angle, row, camera(c), x, p, controls

    return data["actor"], data[master], movie()


def actor(master, level, actions, views, split):
    from resolution import Evaluator
    from face_angles import bearings
    from rotation_set import name

    x = Evaluator(master)
    x.select(level)
    x.close()
    x.r = np.array([1, 2, 3, 4, 5, 7, 8], dtype=np.uint8)[x.part]
    _, _, cams = recorded("angles")

    def movie():
        check = split == "reserved"
        for k in actions:
            posed, _ = x.frame(x.states[k])
            subset = list(bearings(k, views, check))
            rows = observed("angles", k, views, check=check)
            for angle in subset:
                row = rows.get(angle)
                if row is None:
                    row = read(
                        HOME
                        / "angles"
                        / ("reserve" if check else "training")
                        / (name(k, angle) + ".json")
                    )
                yield k, angle, row, cams[angle], x, posed, x.states[k]

    return SUBJECT.stem, x.sha, movie()


PALETTE = dict(
    close=(42, 244, 183),
    opposed=(250, 98, 102),
    deficit=(255, 190, 90),
    excess=(103, 170, 255),
    spurious=(224, 124, 225),
)


def dots(rgb, points, labels):
    image = (rgb * 0.59).astype("B")
    for p, tag in zip(points, labels, strict=True):
        if tag in PALETTE:
            xy = tuple(np.round(p[:2]).astype(int))
            cv2.circle(image, xy, 1, PALETTE[tag], -1, cv2.LINE_AA)
    return Image.fromarray(image)


def add(book, case, name, probe):
    t = probe.report
    confirm = compatibility(t["turn"], t["sag"], probe.points)
    for k, item in t.items():
        stats = item["stats"]
        degree = k == "turn"
        err = stats["median_absolute_error"]
        enough = stats["supported"] >= 24 and stats["usable"] >= 18
        enough = enough and (degree or confirm["sufficient"])
        status = (
            "insufficient"
            if not enough
            else (
                "failed"
                if stats["coverage"] < 0.83 or err > (5.0 if degree else 0.08)
                else "inspect" if err > (2.5 if degree else 0.045) else "close"
            )
        )
        book.add(
            case,
            name,
            "line_" + k,
            status,
            "deg" if degree else "mm",
            error=err if enough else None,
            coverage=stats["coverage"],
            tolerance=0.33 if degree else 0.03,
            details=dict(**stats, depth_consistency=confirm),
        )
        if degree:
            counts = stats["counts"]
            n = stats["usable"]
            for label_name in ["opposed", "deficit", "excess", "spurious"]:
                observed = stats["quiet_seen"] if label_name == "spurious" else n
                used = (
                    stats["quiet"] if label_name == "spurious" else stats["supported"]
                )
                sufficient = used >= 24 and observed >= 18
                count = counts.get(label_name, 0)
                bad = count / max(1, observed)
                book.add(
                    case,
                    name,
                    "fraction_" + label_name,
                    (
                        "insufficient"
                        if not sufficient
                        else (
                            "failed"
                            if bad > 0.24
                            else "inspect" if bad > 0.1 else "close"
                        )
                    ),
                    "%",
                    error=100.0 * bad if sufficient else None,
                    tolerance=3.0,
                    coverage=observed / max(1, used),
                    details=dict(count=count, usable=observed, supported=used),
                )
    for k, item in shape_check(probe.readings, probe.points, probe.step).items():
        e = item["error"]
        enough = item["supported"] >= 24 and item["usable"] >= 18
        book.add(
            case,
            name,
            k,
            (
                "insufficient"
                if not enough
                else (
                    "failed"
                    if e > 6.0 or item["coverage"] < 0.85
                    else "inspect" if e > 3.0 else "close"
                )
            ),
            "deg",
            error=e if enough else None,
            coverage=item["coverage"],
            tolerance=0.4,
            details=item,
        )


def sheet(actor, stage, caption, rows, pixels):
    w = pixels
    h = (
        64
        + sum(
            43 + round(w * probe.photo.shape[0] / probe.photo.shape[1])
            for _, probe in rows
        )
        + 62
    )
    image = Image.new("RGB", (4 * (w + 5) + 19, h), BG)
    g = ImageDraw.Draw(image)
    label(g, (11, 4), f"{actor}    /    {caption}     ·     {stage}", 22, INK, True)
    for i, desc in enumerate(
        ["Photograph", "Possible folds", "Turn in the mesh", "Reopened clay"]
    ):
        label(g, (11 + (w + 5) * i, 36), desc, 18, MUTED)
    y = 62
    for name, p in rows:
        rec = p.report["turn"]
        s = rec["stats"]
        err = (
            f"median error {s['median_absolute_error']:.1f}°"
            if s["usable"] >= 18 and s["supported"] >= 24
            else "insufficient support"
        )
        label(
            g,
            (12, y + 5),
            name.replace("_", " ").title()
            + f"      ·      {s['usable']} of {s['total']} samples comparable      ·      "
            + err,
            17,
            INK,
        )
        y += 33
        cells = [
            Image.fromarray(p.photo),
            dots(p.photo, p.points, ["close"] * len(p.points)),
            dots(p.photo, p.points, rec["labels"]),
            clay(p.frame, p.step, 42),
        ]
        size = w, round(w * p.photo.shape[0] / p.photo.shape[1])
        for i, cell in enumerate(cells):
            image.paste(
                cell.resize(size, Image.Resampling.LANCZOS), (11 + (w + 5) * i, y)
            )
        y += size[1] + 10
    for i, (tag, desc) in enumerate(
        zip(PALETTE, ["Similar", "Opposite", "Too weak", "Too strong", "Extra"])
    ):
        label(g, (11 + i * int(0.8 * w), y + 5), desc, 17, PALETTE[tag], True)
    label(
        g,
        (11, y + 31),
        "Colours on the third panel use normal changes from rest. Gaps may lack reliable evidence.",
        15,
        MUTED,
    )
    return image


def run(master, label_name, actions, views, regions, level, pixels, split, study=None):
    tick = monotonic()
    out = CACHE / valid(label_name)
    out.mkdir(exist_ok=False)
    if not 200 <= pixels <= 1000 or not 0 <= level <= 4:
        raise ValueError("Check sampling")
    if study:
        if split != "fit":
            raise ValueError("Use fixture views")
        person, sha, frames = fixture(study, master, level, actions, views)
        split = "fixture"
    else:
        person, sha, frames = actor(master, level, actions, views, split)
    rules = contract(
        [
            Path(__file__),
            Path(__file__).with_name("windows.py"),
            Path(__file__).with_name("registered.py"),
            ROOT / "pipeline/harness/expression_ridge.py",
            *[
                ROOT / "pipeline/inspection" / (m + ".py")
                for m in ["creases", "projection", "plane", "measure"]
            ],
        ]
    )
    book = Record(person, master, sha, split, "lines", rules)
    for k, angle, row, cam, x, p, controls in frames:
        case = book.case(
            k,
            angle,
            dict(
                source=row["sha"],
                neutral=row["parent"],
                geometry=level,
                pixels=pixels,
                regions=regions,
                warp=row.get("warp"),
                neutral_marks=row.get("neutral"),
            ),
            recipe=signature(controls),
        )
        panels = []
        for region in regions:
            try:
                if row.get("rejected"):
                    raise ValueError("Unreliable motion registration")
                result = measure(row, cam, region, pixels, x, p)
            except ValueError as exc:
                if str(exc) not in {
                    "Truncated observation",
                    "Unreliable motion registration",
                    "No visible anchor landmarks",
                }:
                    raise
                book.add(
                    case,
                    region,
                    "line_turn",
                    "rejected",
                    "deg",
                    coverage=0.0,
                    details=dict(reason=str(exc)),
                )
                continue
            add(book, case, region, result)
            panels.append((region, result))
            with (out / (k + "_" + angle + "_" + region + ".npz")).open("xb") as f:
                np.savez_compressed(
                    f,
                    points=result.points,
                    **{
                        key + "_" + sensor: reading[sensor]
                        for key, reading in result.report.items()
                        for sensor in ("labels", "signal", "value")
                    },
                )
            vals = result.report["turn"]["stats"]
            print(
                case,
                region,
                vals["usable"],
                vals["median_absolute_error"],
                round(monotonic() - tick, 2),
                flush=True,
            )
        if panels:
            filename = k + "_" + angle + ".jpg"
            sheet(person, master, case, panels, min(pixels, 376)).save(
                out / filename, quality=95, subsampling=0
            )
            book.cases[case]["plate"] = filename
        else:
            book.cases[case]["rejected"] = "No usable crop"
    book.save(out, seconds=round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label_name")
    cli.add_argument("--actions", nargs="+", default=["smile"])
    cli.add_argument("--views", nargs="+")
    cli.add_argument(
        "--regions",
        nargs="+",
        choices=[v for v in AREAS if v != "mouth"],
        default=["right_eye", "left_eye", "forehead", "right_fold", "left_fold"],
    )
    cli.add_argument("--level", type=int, default=4)
    cli.add_argument("--pixels", type=int, default=376)
    cli.add_argument("--split", choices=["fit", "reserved"], default="fit")
    cli.add_argument("--study")
    run(**vars(cli.parse_args()))
