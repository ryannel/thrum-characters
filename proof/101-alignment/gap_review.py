"""Audit observed and modelled incisor gaps independently of the lip contour."""

import argparse
from pathlib import Path
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from archive101 import CACHE
from target import read, HOME, SUBJECT
from cache100 import valid, ROOT
from pose_seed import plates, parts, Face, change, ACTIONS
from profile_check import adjusted, lenses, pack
from registered import performance
from plates import label, clay, MINT, AMBER, INK, BG, MUTED, font
from inspection.incisor_gap import sample
from inspection.records import Record, contract, signature, checksum
from inspection.projection import draw
from inspection.visibility import dice
from harness.tooth_window import take


def models(tag, seed, actions, level, records, profile):
    if not seed:
        for k, r in performance(tag, actions, level):
            yield k, r.action, r.tri, r.part, r.sha, r.recipe
        return
    if level != 0:
        raise ValueError("A control seed uses the limit approximation on the cage")
    path = CACHE / valid(tag) / "initial.json"
    d = read(path)
    if (
        d["records"] != records
        or d.get("profile") != profile
        or (
            profile
            and checksum(CACHE / valid(profile) / "trial.json") != d["calibration"]
        )
    ):
        raise ValueError("Check calibration")
    if checksum(HOME / valid(d["master"]) / SUBJECT.blend) != d["prior"]:
        raise ValueError("Master changed")
    f = Face(d["master"], records)
    mat = parts(f)
    for k in actions:
        state = d["actions"][k]["cases"]["start"]["controls"]
        p = change(f.keys, state) + f.origin
        p[: len(f.rest)] = f.L @ p[: len(f.rest)]
        yield k, p, f.t, mat, checksum(path), state


def add(book, key, region, obs, pred, reliable):
    report = pred.compare(obs)
    info = dict(target=obs.report(), model=pred.report(), comparison=report)
    seen = pred.valid & obs.valid
    coverage = float(seen.sum() / max(1, obs.valid.sum()))
    for name in ("upper", "lower", "gap"):
        opt = {}
        if not reliable:
            status = "weak"
        elif report["shared_mm"] < 3.0:
            status = "insufficient"
        else:
            delta = getattr(pred, name)[seen] - getattr(obs, name)[seen]
            status = "inspect" if np.median(abs(delta)) < 1.0 else "failed"
            opt = dict(
                error=float(np.median(abs(delta))),
                stations={str(i): float(abs(v)) for i, v in zip(obs.x[seen], delta)},
            )
        book.add(
            key,
            region,
            name,
            status,
            "mm",
            coverage=coverage,
            details=info,
            tolerance=0.32,
            **opt,
        )
    # Loss must still be a scored row if all paired intersections vanished.
    book.add(
        key,
        region,
        "unpaired",
        ("missing" if coverage < 0.7 else "inspect") if reliable else "weak",
        "mm",
        coverage=coverage,
        error=report["lost_mm"] if reliable else None,
        tolerance=0.64,
        details=info,
    )


def panel(a, q, s, title, reliable):
    photo = a.copy()
    d = ImageDraw.Draw(photo)
    for name, col in [("upper", MINT), ("lower", AMBER)]:
        y = s.anchor[1] + getattr(q, name) / q.step
        for x, r in zip(q.x[q.valid], y[q.valid]):
            # Only mark a subset so that contours remain visible.
            if x % 4 < 2:
                d.line((int(x), round(r), int(x) + 1, round(r)), fill=col, width=2)
    a = photo.crop((55, 62, 545, 349))
    box = Image.new("RGB", (490, 327), BG)
    box.paste(a, (0, 40))
    d = ImageDraw.Draw(box)
    label(d, (9, 7), title, 19, INK, True)
    mm = q.report()
    msg = "No paired rays" if not q.valid.any() else f'{mm["gap"]:.2f} mm gap'
    if not reliable:
        msg = "Weak  /  " + msg
    label(
        d, (box.width - 10 - d.textlength(msg, font=font(17, False)), 9), msg, 17, MUTED
    )
    return box


def plate(s, g, p, tri, mat, book, key, tag):
    a = draw(s.camera, s.plane, p, tri, mat)
    select = np.isin(mat, [5, 6, 8])
    b = draw(s.camera, s.plane, p, tri[select], mat[select])
    ref = take(s, g)
    confidence = float(
        min(g[k].split_dice for k in ("lower_teeth", "upper_teeth", "opening"))
    )
    reliable = ref.width >= 6.0 and confidence >= 0.58
    out = [panel(Image.fromarray(s.rgb), ref, s, "Reference", reliable)]
    summary = []
    for mode, c, title in [("arch", b, "Behind lips"), ("visible", a, "Visible")]:
        pred = sample(c.part == 5, c.part == 6, s.anchor, s.plane.step)
        if mode == "visible":
            for j, k in [(5, "upper_teeth"), (6, "lower_teeth")]:
                r = g[k]
                value = dice(c.part == j, r.likely)
                strong = (
                    r.split_dice >= 0.58 and r.likely.sum() * s.plane.step**2 >= 4.0
                )
                book.add(
                    key,
                    mode,
                    k,
                    "inspect" if strong else "weak",
                    "loss",
                    error=1.0 - value if strong else None,
                    tolerance=0.025,
                    details=dict(
                        dice=value, area=float(r.likely.sum() * s.plane.step**2)
                    ),
                )
        add(book, key, mode, ref, pred, reliable)
        im = clay(c, s.plane.step)
        if mode == "arch":
            # Keep the full dental trace available. Fade the occluded region.
            t = np.asarray(im).copy()
            mask = ~g["opening"].likely
            t[mask] = (t[mask] * 0.20 + np.array(BG) * 0.8).astype("B")
            im = Image.fromarray(t)
        out.append(panel(im, pred, s, title, reliable))
        summary.append(pred.report().get("gap"))
    block = Image.new("RGB", (3 * 495 + 10, 383), BG)
    for i, cell in enumerate(out):
        block.paste(cell, (8 + i * 495, 45))
    d = ImageDraw.Draw(block)
    label(d, (16, 10), f"{tag}    /    {s.action}    /    {s.bearing}", 22, INK, True)
    label(d, (700, 11), "Upper edge", 18, MINT)
    label(d, (838, 11), "Lower edge", 18, AMBER)
    label(
        d,
        (1005, 11),
        f"Reference support  {ref.width:.1f} mm    /    repeat  {confidence:.2f}",
        17,
        MUTED,
    )
    print(key, "strong" if reliable else "weak", ref.report().get("gap"), summary)
    return block


def run(
    tag,
    out,
    *,
    seed=False,
    actions=ACTIONS,
    level=0,
    records="angles",
    sensor="headoral2",
    profile=None,
):
    start = monotonic()
    path = CACHE / valid(out)
    path.mkdir()
    alt = lenses(profile, records) if profile else {}
    here = Path(__file__)
    rules = contract(
        [
            here,
            here.with_name("pose_seed.py"),
            here.with_name("registered.py"),
            here.with_name("profile_check.py"),
            here.with_name("cast101.py"),
            here.with_name("mouth.py"),
            ROOT / "pipeline/harness/tooth_window.py",
            *[
                ROOT / "pipeline/inspection" / (k + ".py")
                for k in ("incisor_gap", "visibility", "projection", "plane")
            ],
        ]
    )
    book = None
    for k, p, t, m, sha, state in models(tag, seed, actions, level, records, profile):
        if book is None:
            book = Record(SUBJECT.stem, tag, sha, "fit", "incisors", rules)
        for old, g, digest in plates(k, records, sensor):
            s = adjusted(old, alt, records)
            if s.profile or abs(s.camera.R[2, 0]) > 0.4:
                continue
            fn = k + "_" + s.bearing + ".jpg"
            case = book.case(
                k,
                s.bearing,
                dict(
                    photo=s.source,
                    measure=digest,
                    camera=pack(s.camera),
                    anchor=s.anchor.tolist(),
                    plane=[
                        s.plane.center.tolist(),
                        float(s.plane.pitch),
                        float(s.plane.step),
                    ],
                    level=level,
                    seed=seed,
                ),
                recipe=signature(state),
                plate=fn,
            )
            plate(s, g, p, t, m, book, case, tag).save(
                path / fn, quality=96, subsampling=0
            )
    seconds = round(monotonic() - start, 2)
    book.save(path, seconds=seconds, profile=profile, seed=seed)
    print(out, seconds)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("out")
    cli.add_argument("--seed", action="store_true")
    cli.add_argument("--profile")
    cli.add_argument("--records", default="angles")
    cli.add_argument("--sensor", default="headoral2")
    cli.add_argument("--level", type=int, default=0)
    cli.add_argument("--actions", nargs="+", default=ACTIONS)
    run(**vars(cli.parse_args()))
