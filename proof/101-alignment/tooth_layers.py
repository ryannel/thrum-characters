"""Identify the depth and the template crown behind an oral visibility mismatch."""

import argparse
from pathlib import Path
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from face_angles import observed
from mouth import measured, GROUPS, CACHE, read, infer
from cache100 import valid, ROOT
from target import SUBJECT
from registered import performance
from cast101 import sources
from plates import label, INK, MINT, MUTED, BG, AMBER
from inspection.records import Record, contract, signature, checksum
from inspection.tooth_depth import render
from inspection.oral_checks import challenge
from inspection.projection import draw

PEACH = (248, 145, 112)
LILAC = (184, 146, 249)
BLUE = (90, 186, 242)
SKIN = (242, 211, 97)
OTHER = (206, 99, 130)


def panel(master, s, screen, scores, status):
    w, h = s.plane.size
    height = h + 200
    frame = Image.new("RGB", (2 * w + 42, 2 * height + 94), BG)
    brush = ImageDraw.Draw(frame)
    label(
        brush,
        (15, 15),
        master + "    /    " + s.action + "    ·    " + s.bearing,
        24,
        INK,
        True,
    )
    label(
        brush,
        (714, 21),
        "Camera depth in mm     /     Projected area in mm²",
        17,
        MUTED,
    )
    for j, (arch, d) in enumerate(scores.items()):
        y = 63 + height * j
        score = d.stats["profile"]
        label(brush, (15, y), arch.title(), 20, INK, True)
        label(brush, (150, y), status[arch], 16, AMBER, True)
        label(
            brush,
            (630, y),
            "Nearest projected crowns    /    Signed by template side",
            17,
            MUTED,
        )
        rgb = s.rgb.copy()
        rgb[d.rays.displaced] = BLUE
        rgb[d.rays.blocked] = OTHER
        rgb[d.rays.blocked & (screen.part == 1)] = SKIN
        rgb[d.rays.blocked & (screen.part == 7)] = MINT
        rgb[d.near_gum] = PEACH
        rgb[d.deep_gum] = LILAC
        overlay = np.array(s.rgb * 0.17, dtype="B")
        for a in range(-7, 8):
            if a == 0:
                continue
            base = 138 + 73 * np.cos(
                np.arange(3) * 2 + abs(a) * 1.71 + (0.9 if a < 0 else 0)
            )
            if a < 0:
                base = base[[2, 1, 0]]
            overlay[d.crown == a] = base.astype("B")
        overlay[d.crossed] = [254, 250, 242]
        for x, path in [(14, rgb), (w + 28, overlay)]:
            frame.paste(Image.fromarray(path), (x, y + 34))
        y += h + 44
        items = [
            ("No crown", BLUE, d.stats["displaced"]),
            ("Skin", SKIN, score["skin"]),
            ("Tongue", MINT, score["tongue"]),
            ("Gum  ≤5 mm", PEACH, score["local_gum"]),
            ("Gum  >5 mm", LILAC, score["remote_gum"]),
            ("Other arch", OTHER, score["other_arch"]),
        ]
        for col, (name, c, val) in enumerate(items):
            x = 15 + col * 200
            label(brush, (x, y), name, 17, c, True)
            label(brush, (x, y + 27), f"{val:.1f}", 22)
        label(
            brush,
            (15, y + 64),
            f'White on right    ·    Crown and gum on opposite sides    {score["opposite_gum"]:.1f} mm²',
            17,
            INK,
            True,
        )
        text = "No hidden gum measurements"
        if "8" in d.stats["by_blocker"]:
            txt = d.stats["by_blocker"]["8"]
            text = (
                "Depth behind gum    "
                + "   /   ".join(f"{n:.1f}" for n in txt["p10_50_90_mm"])
                + " mm    ·    P10, P50, P90"
            )
        label(brush, (15, y + 96), text, 17, MUTED)
    label(
        brush,
        (15, frame.height - 32),
        "Only high-confidence misses outside the registration band are coloured. Opposite-side hits can be near or far.",
        17,
        MUTED,
    )
    return frame


def run(
    master,
    label,
    actions,
    views=None,
    source="headoral2",
    records="angles",
    level=1,
    split="fit",
):
    tick = monotonic()
    out = CACHE / valid(label)
    src = CACHE / valid(source)
    entry = read(src / "probes.json")
    if (
        checksum(CACHE / valid(entry["model"]) / "receipt.json") != entry["calibration"]
        or entry["actor"] != SUBJECT.stem.lower()
    ):
        raise ValueError("Check calibration or actor")
    held = split == "reserved"
    root = ROOT / "pipeline/inspection"
    here = Path(__file__)
    rules = contract(
        [
            here,
            here.with_name("mouth.py"),
            here.with_name("registered.py"),
            here.with_name("cast101.py"),
            *[
                root / (name + ".py")
                for name in (
                    "layers",
                    "tooth_depth",
                    "plane",
                    "projection",
                    "oral_checks",
                    "visibility",
                )
            ],
        ]
    )
    book = None
    out.mkdir()
    for k, pose in performance(master, actions, level):
        if book is None:
            book = Record(SUBJECT.stem, master, pose.sha, split, "crowns", rules)
        subset = observed(records, k, views, check=held)
        if not subset:
            raise ValueError("No views for " + k)
        for shot in sources([k], records, reserve=held, angles=views):
            n = shot.bearing
            row = subset[n]
            prob, sup, code = measured(src, entry, shot)
            ref = {name: infer(prob, c, sup.shape, sup) for name, c in GROUPS.items()}
            check = challenge(
                shot.rgb, shot.plane.step, ref["opening"].possible, ref["enamel"].likely
            )
            cam = shot.camera
            # The prior study camera object has an explicit pixel-to-world differential.
            cal = signature(
                dict(
                    R=cam.R.tolist(),
                    pitch=float(shot.plane.pitch),
                    step=shot.plane.step,
                    center=shot.plane.center.tolist(),
                    probe=cam.project(
                        np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
                    ).tolist(),
                )
            )
            fn = k + "_" + n + ".jpg"
            case = book.case(
                k,
                n,
                dict(
                    image=shot.source,
                    labels=code,
                    neutral=row["parent"],
                    warp=signature(row["warp"]),
                    calibration=entry["calibration"],
                    camera=cal,
                    level=level,
                    margin=max(0.3, float(shot.residual)),
                ),
                recipe=signature(pose.recipe),
                plate=fn,
            )
            screen = draw(shot.camera, shot.plane, pose.action, pose.tri, pose.part)
            scores = {}
            status = {}
            for name, tag in (("upper", 5), ("lower", 6)):
                target = ref[name + "_teeth"]
                a = scores[name] = render(shot, pose, screen, tag, target)
                s = a.stats
                confidence = float(target.split_dice)
                state = (
                    "insufficient"
                    if s["core"] < 4
                    else (
                        "weak"
                        if confidence < 0.64 or check.status == "failed"
                        else "inspect"
                    )
                )
                status[name] = state + (
                    "    ·    sensor conflict" if check.status == "failed" else ""
                )
                for field, value in {
                    **s["profile"],
                    "absent": s["displaced"],
                    "excess": s["excess"],
                }.items():
                    book.add(
                        case,
                        name,
                        field,
                        state,
                        "mm²",
                        error=value if state == "inspect" else None,
                        tolerance=2.0,
                        coverage=confidence,
                        details=dict(s, check=check.status),
                    )
            sheet = panel(master, shot, screen, scores, status)
            sheet.save(out / fn, quality=95, subsampling=0)
            print(
                case,
                status,
                [
                    round(scores["upper"].stats["profile"][key], 1)
                    for key in ["local_gum", "remote_gum", "opposite_gum"]
                ],
            )
    if book is None:
        raise ValueError("Missing cases")
    book.save(
        out,
        level=level,
        seconds=round(monotonic() - tick, 2),
        source=source,
        records=records,
    )
    print(master, label, len(book.rows), round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--actions", nargs="+", default=["smile", "aa"])
    cli.add_argument("--views", nargs="+")
    cli.add_argument("--source", default="headoral2")
    cli.add_argument("--records", default="angles")
    cli.add_argument("--level", type=int, choices=[0, 1, 2], default=1)
    cli.add_argument("--split", choices=["fit", "reserved"], default="fit")
    run(**vars(cli.parse_args()))
