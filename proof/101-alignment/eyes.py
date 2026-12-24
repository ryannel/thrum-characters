"""Audit both eyelids and gaze under calibrated neutral and action photographs."""

from time import monotonic
from pathlib import Path
import argparse
import numpy as np
from PIL import Image, ImageDraw
import cv2
from cache100 import verify, valid, proof, ROOT
from target import read, HOME, SUBJECT
from face_angles import observed, recorded, bearings
from rotation_set import name
from registered import performance
from harness.stage import apply
from orbital import RINGS
from inspection.plane import Plane
from inspection.projection import draw
from inspection.ocular import contour, analyze
from inspection.records import Record, contract, signature
from plates import clay, label, BG, INK, AMBER, MINT, MUTED
from archive101 import CACHE
from response100 import load_recipe
from functools import lru_cache


@lru_cache(maxsize=60)
def reverse(k):
    """Second measurement of the same pixels. Cache locally once per source."""
    obj = verify(k)
    from portraits import model, WEIGHTS, FACE

    folder = CACHE / ".mirrors"
    folder.mkdir(exist_ok=True)
    file = folder / (obj["sha"] + "-" + WEIGHTS[FACE] + ".npy")
    if not file.exists():
        import mediapipe as mp

        im = np.array(proof(k))
        sample = mp.Image(
            image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im[:, ::-1])
        )
        r = model().detect(sample)
        if not r.face_landmarks:
            raise ValueError("Missing second measurement")
        pts = (
            np.array([(1.0 - p.x, p.y) for p in r.face_landmarks[0]]) * obj["size"]
            - 0.5
        )
        with file.open("xb") as h:
            np.save(h, pts, allow_pickle=False)
    pts = np.load(file, allow_pickle=False)
    if pts.shape != (478, 2) or not np.isfinite(pts).all():
        raise ValueError("Check second reading")
    return pts


def source(row, side):
    upper, lower, pupil = RINGS[side]
    base = np.array(row["neutral"])
    # The window follows the reference pupil at rest, never the pose.
    plane = Plane(base[pupil], row["pitch"], (480, 288), 0.091)
    references = []
    images = []
    for k, mark, warp in [
        ("ref", "neutral", np.eye(2, 3)),
        ("key", "marks", np.array(row["warp"])),
    ]:
        im = np.asarray(proof(row[k]))
        images.append(plane.photo(im, warp))
        a = contour(plane, np.array(row[mark]), side)
        b = contour(plane, apply(warp, reverse(row[k])), 1 - side)
        references.append((a, b))
    return plane, images, references


def ring_coordinate(pose, eyes):
    from inspect_master import evaluated, bpy
    from harness.socket import lining
    from conform import islands

    body = bpy.data.objects["Master"]
    key = "ReviewOrbitalSurface"
    q, _, island = islands()
    val = np.full(len(body.data.vertices), 16.0, dtype="f")
    for s in ["Left", "Right"]:
        rows = eyes[s + "rings"]
        ib = lining(q, rows[0])
        val[ib] = -np.arange(len(ib))[:, None]
        val[rows] = np.arange(len(rows))[:, None]
    before = evaluated(1, False)
    attr = body.data.attributes.new(key, type="FLOAT", domain="POINT")
    attr.data.foreach_set("value", val)
    after = evaluated(1, False)
    if np.abs(before - after).max() > 0.0002:
        raise ValueError("Attribute changed positions")
    mesh = body.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    v = np.full(len(before), 16.0, dtype="f")
    mesh.attributes[key].data.foreach_get("value", v[: len(mesh.vertices)])
    return v[pose.source_indices]


def trace(cam, plane, pose, ring, side):
    mesh = []
    renders = []
    for p in (pose.neutral, pose.action):
        f = draw(cam, plane, p, pose.tri, pose.part)
        coord = f.sample(ring[:, None], pose.tri).squeeze()
        xy = p[np.unique(pose.tri[pose.part == 4])]
        x = xy[:, 0]
        anchor = xy[(x > x.mean()) if side else (x < x.mean())].mean(0)
        pupil = plane.uv(cam.project(anchor)[:2])
        renders.append(np.asarray(clay(f, plane.step)))
        mesh.append((np.isin(f.part, [2, 3, 4]), (f.part == 1) & (coord < 0.0), pupil))
    return mesh, renders


def plate(k, bearing, rows, master):
    win = Image.new("RGB", (1226, 118 + 2 * len(rows) * 266), BG)
    title = ImageDraw.Draw(win)
    label(
        title, (14, 9), f"{master}    /    {k.upper()}    ·    {bearing}", 23, INK, True
    )
    label(title, (14, 44), "Reference        /        gold contour", 17, MUTED)
    label(title, (420, 44), "Evaluated geometry", 17, MUTED)
    label(title, (826, 44), "Globe   ·   lining   ·   photo boundary", 17, MUTED)
    i = 0
    for side, images, renders, refs, mesh, stats in rows:
        for j, (im, cl, (e, other), (visible, lining, pupil)) in enumerate(
            zip(images, renders, refs, mesh)
        ):
            tag = "neutral" if j == 0 else "posed"
            z = stats[tag]
            y = 76 + i * 266
            i += 1
            base = im.copy()
            dest = np.full_like(im, (37, 51, 60))
            dest[visible] = (63, 178, 165)
            dest[lining] = (173, 116, 227)

            def line(buf, pts, col, w):
                cv2.polylines(
                    buf, [np.rint(pts).astype("i")], True, col, w, cv2.LINE_AA
                )

            line(base, e.outline, (236, 196, 98), 1)
            line(dest, other.outline, (135, 160, 191), 2)
            line(dest, e.outline, (255, 212, 105), 2)
            if not e.closed:
                cv2.drawMarker(
                    dest,
                    np.rint(e.pupil).astype(int),
                    (255, 212, 105),
                    cv2.MARKER_CROSS,
                    16,
                    2,
                )
                cv2.drawMarker(
                    dest, np.rint(pupil).astype(int), INK, cv2.MARKER_CROSS, 15, 2
                )
            for x, cell in enumerate((base, cl, dest)):
                win.paste(
                    Image.fromarray(cell).resize((398, 239), Image.Resampling.LANCZOS),
                    (12 + x * 403, y),
                )
            ink = MINT if stats["coverage"] > 0.0 else AMBER
            label(
                title,
                (12, y + 241),
                f"{side}   ·   {tag}     {z['expected']:.1f} mm² estimated",
                15,
                ink,
            )
            label(
                title,
                (419, y + 241),
                f"Visible globe     {z['visible']:.1f} mm²",
                15,
                INK,
            )
            label(
                title,
                (822, y + 241),
                f"Lining     {z['lining']:.1f} mm²     ·     mirror Dice {stats['agreement'][j]['agreement']:.2f}",
                15,
                ink,
            )
    label(
        title,
        (13, 82 + i * 266),
        "Gold follows the photographic estimate. Blue is a mirrored reading. Purple is the inner lid surface, not a hole.",
        16,
        MUTED,
    )
    return win


def run(master, label, actions, level=2, split="fit", views=None):
    start = monotonic()
    out = CACHE / valid(label)
    spec, data, cams = recorded("angles")
    bank = np.load(HOME / load_recipe(master)[1]["src"] / "blink.npz")
    library = ROOT / "pipeline/inspection"
    from portraits import WEIGHTS, FACE

    rules = contract(
        [
            Path(__file__),
            Path(__file__).with_name("registered.py"),
            ROOT / "pipeline/orbital.py",
        ]
        + [
            library / (k + ".py")
            for k in ("ocular", "plane", "projection", "records", "visibility")
        ]
    )
    book = None
    check = split == "reserved"
    out.mkdir(exist_ok=False)
    for k, pose in performance(master, actions, level):
        if book is None:
            book = Record(SUBJECT.home.name, master, pose.sha, split, "eye", rules)
            ring = ring_coordinate(pose, bank)
        subset = [v for v in bearings(k, views, check) if v not in ("left", "right")]
        if not subset:
            raise ValueError("Missing non-profile camera")
        recorded_views = observed("angles", k, subset, check=check)
        for bearing in subset:
            if bearing not in recorded_views:
                bad = read(
                    HOME
                    / "angles"
                    / ("reserve" if check else "training")
                    / (name(k, bearing) + ".json")
                )
                case = book.case(
                    k,
                    bearing,
                    dict(
                        source=bad["sha"],
                        neutral=bad["parent"],
                        rejected=bad["rejected"],
                    ),
                    rejected=bad["rejected"],
                )
                book.add(case, "registration", "camera", "rejected", "mm", coverage=0.0)
                continue
            row = recorded_views[bearing]
            sides = {"right45": [0], "left45": [1]}.get(bearing, [0, 1])
            evidence = []
            readings = {}
            skips = {}
            for side in sides:
                who = "LR"[1 - side]
                try:
                    plane, photos, refs = source(row, side)
                except ValueError as exc:
                    if str(exc) not in (
                        "Truncated eye",
                        "Check canthi",
                        "Missing second measurement",
                        "Truncated observation",
                    ):
                        raise
                    skips[who] = str(exc)
                    continue
                mesh, renders = trace(cams[bearing], plane, pose, ring, side)
                table, stats = analyze(
                    refs, mesh, plane.step, row["residual_px"][0] * row["pitch"]
                )
                evidence.append((who, photos, renders, refs, mesh, stats))
                stable = [[v.outline.tolist() for v in pair] for pair in refs]
                readings[who] = dict(
                    outlines=stable,
                    pupils=[[v.pupil.tolist() for v in pair] for pair in refs],
                )
                stats["table"] = table
            frame = dict(
                record={i: v for i, v in row.items() if i != "seconds"},
                detector=WEIGHTS[FACE],
                level=level,
                readings=readings,
                skips=skips,
            )
            case = book.case(
                k,
                bearing,
                frame,
                recipe=signature(pose.recipe),
                residual_mm=row["residual_px"][0] * row["pitch"],
            )
            for who, reason in skips.items():
                book.add(
                    case,
                    who,
                    "reading",
                    "rejected",
                    "mm",
                    coverage=0.0,
                    details=dict(reason=reason),
                )
            for who, *_, stats in evidence:
                for q in stats.pop("table"):
                    book.add(
                        case,
                        "eye." + who,
                        q.pop("channel"),
                        q.pop("status"),
                        q.pop("unit"),
                        **q,
                    )
                book.cases[case][who] = stats
            if evidence:
                path = out / (k + "_" + bearing + ".jpg")
                plate(k, bearing, evidence, master).save(
                    path, quality=95, subsampling=0
                )
                book.cases[case]["plate"] = path.name
            else:
                book.cases[case]["rejected"] = "Missing eye evidence"
            print(
                case,
                [
                    (
                        v[0],
                        round(v[-1]["coverage"], 2),
                        round(v[-1]["posed"]["visible"], 1),
                    )
                    for v in evidence
                ],
                skips,
                flush=True,
            )
    duration = round(monotonic() - start, 2)
    book.save(out, level=level, seconds=duration)
    print(master, len(book.rows), duration)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--actions", nargs="+", default=["smile", "blink", "aa", "sad"])
    cli.add_argument("--views", nargs="+")
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--split", choices=["fit", "reserved"], default="fit")
    run(**vars(cli.parse_args()))
