"""Audit what was performed in each picture. Publish the failed takes too."""

import argparse
from dataclasses import dataclass
from time import monotonic
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from cache100 import verify, read, valid, write, digest, folder, ROOT, proof
from target import HOME, SUBJECT
from take100 import arrays, PINS
from body_guides import camera, FRAMES, ANGLES, transforms
from history import CACHE
from inspection.records import Record, contract, signature
from inspection.body_pose import (
    observed,
    body_points,
    calibrate,
    articulation,
    projected_links,
    rank,
    NAMES,
    WIRES,
)
from plates import label, BG, MINT, AMBER, INK, MUTED
from audit101 import expected, held

SIZE = (682, 1023)
PINK = (247, 129, 117)
BLUE = (108, 166, 224)


def attempts(split):
    if split not in ("fit", "reserved"):
        raise ValueError("Check body partition")
    for k in sorted(expected()):
        if not k.startswith("motion_") or held(k) != (split == "reserved"):
            continue
        _, name, view = k.split("_")
        state = {"strict": "stand", "reverse": "bend", "planted": "bend"}.get(
            name, name
        )
        yield k, name, state, view


def coordinates(k):
    rec = verify(k)
    pilot = folder(k) / "motion"
    data = read(pilot / "pose.json")
    if (
        data["source"] != rec["sha"]
        or data["data"] != digest(pilot / "pose.npz")
        or data["models"] != digest(PINS)
        or data["regions"]["full"]["box"] != [0, 0, *rec["size"]]
    ):
        raise ValueError("Unrecognised joint measurement")
    with arrays(k, "motion", "pose") as obs:
        uv, confidence = observed(obs["pose"], SIZE)
    inputs = dict(source=rec["sha"], joints=data["data"], models=data["models"])
    return uv, confidence, inputs


def fragments(k):
    from inspection.fragments import outside
    from calipers import measure, person
    from take100 import observation
    import cv2

    inputs, _ = observation(k, "motion")
    rgb, _, _ = measure(k)
    with arrays(k, "motion", "normal") as file:
        field = np.stack([file["normal"], file["normal_flip"]])
    status = outside(
        cv2.resize(rgb, SIZE, interpolation=cv2.INTER_AREA), person(k, SIZE), field
    )
    return dict(
        state=status.state,
        components=status.components,
        support=round(status.support, 5),
        reason=status.reason,
        inputs=signature(dict(obs=inputs, outline=read(folder(k) / "outline.json"))),
    )


def intake(book, case, rec):
    seen = rec["state"]
    usable = seen != "insufficient"
    pixels = sum(s["pixels"] for s in rec["components"])
    book.add(
        case,
        "frame",
        "fragments",
        "inspect" if seen == "clear" else seen,
        "pixels",
        coverage=rec["support"],
        tolerance=0.0,
        error=float(pixels) if usable else None,
        details=rec,
    )


def stamp_case(canvas, rec):
    if rec["state"] == "clear":
        return
    draw = ImageDraw.Draw(canvas)
    for fragment in rec["components"]:
        x, y, w, h = fragment["box"]
        x0 = 14 + 488 * x / SIZE[0]
        y0 = 98 + 732 * y / SIZE[1]
        draw.rectangle(
            (x0 - 4, y0 - 4, x0 + 488 * w / SIZE[0] + 4, y0 + 732 * h / SIZE[1] + 4),
            outline=PINK,
            width=4,
        )
    label(
        draw,
        (18, 838),
        "Reference on hold    /    "
        + ("unexplained region" if rec["components"] else rec["reason"]),
        17,
        PINK,
        True,
    )


def receipt(k, points, view, height):
    uv, confidence, inputs = coordinates(k)
    fit = calibrate(points, uv, confidence, camera(view), height)
    stats = dict(
        angles=articulation(points, uv, fit, height),
        links=projected_links(points, uv, fit, height),
        scale=fit.scale,
        center=fit.center.tolist(),
        residual_mm=fit.residual.tolist(),
        confidence=confidence.tolist(),
        rank=rank(fit, height),
        height=height,
        yaw=ANGLES[view],
    )
    return fit, uv, inputs, stats


def picture(k, points, uv, fit):
    rgb = proof(k).resize(SIZE, Image.Resampling.LANCZOS)
    im = Image.blend(rgb, Image.new("RGB", SIZE, (14, 24, 33)), 0.31)
    draw = ImageDraw.Draw(im)
    model = fit.pixels(points)
    for p, c in ((model, AMBER), (uv, MINT)):
        for a, b in WIRES:
            draw.line([tuple(p[a]), tuple(p[b])], (19, 31, 42), 7)
            draw.line([tuple(p[a]), tuple(p[b])], c, 4)
        for x, y in p:
            draw.ellipse([x - 7, y - 7, x + 7, y + 7], fill=c, outline=BG, width=2)
    for i, err in enumerate(fit.residuals()):
        if err > 52:
            draw.line([tuple(model[i]), tuple(uv[i])], PINK, 4)
    return im


def sheet(k, points, uv, fit, stats):
    im = Image.new("RGB", (1040, 873), BG)
    b = ImageDraw.Draw(im)
    label(
        b,
        (20, 15),
        k.replace("motion_", "").replace("_", "  /  ").title(),
        28,
        INK,
        True,
    )
    label(b, (20, 58), "Image joints", 18, MINT, True)
    label(b, (174, 58), "Rig", 18, AMBER, True)
    label(b, (256, 58), "Offsets over 52 mm", 18, PINK, True)
    im.paste(
        picture(k, points, uv, fit).resize((488, 732), Image.Resampling.LANCZOS),
        (14, 98),
    )
    for x, s in [(536, "Joint"), (735, "Left / Right"), (901, "Median")]:
        label(b, (x, 54), s, 17, MUTED, True)
    label(b, (536, 82), "Projected error   ·   mm   ·   anatomical sides", 17, INK)
    for i, key in enumerate(NAMES[::2]):
        name = key.removeprefix("left_")
        y = 114 + 34 * i
        err = fit.residuals()[2 * i : 2 * i + 2]
        label(b, (536, y), name.capitalize(), 17, INK)
        for x, n in zip([749, 824, 918], [*err, np.median(err)]):
            label(b, (x, y), f"{n:.0f}", 17, PINK if n > 52 else INK)
    label(b, (536, 347), "Suitability for local surface comparison", 20, INK, True)
    for x, s in [(536, "Segment"), (704, "Tilt"), (783, "Length Δ"), (899, "Decision")]:
        label(b, (x, 388), s, 16, MUTED, True)
    for i, (name, record) in enumerate(stats["links"].items()):
        y = 425 + 32 * i
        angle = record["angle"]
        state = record["status"]
        label(b, (536, y), name.replace("_", " ").title(), 16, INK)
        label(b, (704, y), f"{angle:.0f}°" if angle is not None else "—", 16, INK)
        label(b, (783, y), f"{record['span_mm']:+.0f} mm", 16, INK)
        label(
            b,
            (899, y),
            "short" if state == "foreshortened" else state,
            16,
            dict(rejected=PINK, caution=AMBER, usable=MINT).get(state, MUTED),
            True,
        )
    label(b, (536, 764), "One framing adjustment. No joint or skin refit.", 17, MUTED)
    label(b, (536, 791), "Short segments have poor projected leverage.", 17, MUTED)
    label(b, (536, 818), "Depth and hidden joints need a second view.", 17, MUTED)
    return im


def add(current, case, fit, stats):
    for i, name in enumerate(NAMES):
        valid = bool(fit.usable()[i])
        err = float(fit.residuals()[i])
        current.add(
            case,
            name,
            "position",
            (
                "insufficient"
                if not valid
                else ("failed" if err > 0.034 * stats["height"] else "inspect")
            ),
            "mm",
            error=round(err, 4) if valid else None,
            tolerance=3.0,
            coverage=float(np.clip(fit.confidence[i], 0.0, 1.0)),
            details=dict(
                direction=fit.residual[i].tolist(), score=float(fit.confidence[i])
            ),
        )
    for name, row in stats["angles"].items():
        value = row["delta"]
        current.add(
            case,
            name,
            "projected_bend",
            (
                "insufficient"
                if value is None
                else ("failed" if abs(value) > 15.0 else "inspect")
            ),
            "°",
            error=abs(value) if value is not None else None,
            coverage=float(value is not None),
            tolerance=2.0,
            details=row,
        )
    for name, row in stats["links"].items():
        v = row["angle"]
        bad = row["status"] in ("insufficient", "foreshortened")
        flag = "failed" if row["status"] == "rejected" else "inspect"
        for k, unit, value, tol in (
            ("axis", "°", v, 1.5),
            ("span", "mm", abs(row["span_mm"]), 5.0),
        ):
            current.add(
                case,
                name,
                k,
                "insufficient" if bad else flag,
                unit,
                error=None if bad else value,
                coverage=float(not bad),
                tolerance=tol,
                details=(
                    row
                    if k == "span"
                    else dict(
                        tilt=row["angle"],
                        status=row["status"],
                        projected_lengths=[row["observed"], row["mesh"]],
                    )
                ),
            )


def run(master, label_name, split="fit"):
    from inspect_master import evaluated, open_file

    if SUBJECT.stem.lower() != "nessa":
        raise ValueError("These stage 101 body images belong to Nessa")
    source = HOME / valid(master)
    sha = digest(source / SUBJECT.blend)
    if sha != read(source / "master.json")["sha256"]:
        raise ValueError("Check guide master")
    out = CACHE / valid(label_name)
    out.mkdir(exist_ok=False)
    reference = Path(__file__).parent
    rules = contract(
        [
            Path(__file__),
            reference / "body_guides.py",
            ROOT / "pipeline/inspection/body_pose.py",
            ROOT / "pipeline/inspection/fragments.py",
            ROOT / "proof/100-cast/calipers.py",
        ]
    )
    current = Record(SUBJECT.stem, master, sha, split, "pose", rules)
    start = monotonic()
    body, rig = open_file(source)
    body.modifiers["Sculpt detail"].levels = 0
    v, t, r = evaluated(1)
    height = float(np.ptp(v[np.unique(t[r == 0]), 1]))
    data = {}
    for state, f in FRAMES.items():
        evaluated(f, False)
        data[state] = body_points(transforms(rig))
    entries = {}
    for k, name, state, view in attempts(split):
        points = data[state]
        fit, uv, inputs, stats = receipt(k, points, view, height)
        check = fragments(k)
        stats["intake"] = check
        plate = k + ".jpg"
        case = current.case(
            name,
            view,
            {
                **inputs,
                "intake": check["inputs"],
                "frame": FRAMES[state],
                "yaw": ANGLES[view],
            },
            plate=plate,
        )
        add(current, case, fit, stats)
        intake(current, case, check)
        canvas = sheet(k, points, uv, fit, stats)
        stamp_case(canvas, check)
        canvas.save(out / plate, subsampling=0, quality=95)
        entries[k] = dict(state=state, bearing=view, reference=inputs, statistics=stats)

    # Keep one named rejection when every available attempt failed.
    def key_for(k):
        stat = entries[k]["statistics"]
        return (stat["intake"]["state"] != "clear", stat["rank"])

    best = {}
    for k, item in entries.items():
        slot = item["state"] + "/" + item["bearing"]
        if slot not in best or key_for(k) < key_for(best[slot]):
            best[slot] = k
    write(
        out / "placements.json",
        dict(
            actor=SUBJECT.stem,
            source=master,
            sha=sha,
            split=split,
            items=entries,
            selected=best,
            rules=rules,
        ),
    )
    current.save(out, seconds=round(monotonic() - start, 2), selected=best)
    print(label_name, best, round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label_name")
    cli.add_argument("--split", choices=("fit", "reserved"), default="fit")
    run(**vars(cli.parse_args()))
