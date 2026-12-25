"""Audit first-hit regressions with a shared uncertain reference and the studio silhouette."""

import argparse
from dataclasses import asdict
from time import monotonic
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2
from screens108 import OUT, valid, write, read, digest, load
from cache100 import verify, proof
from inspection.oral_checks import challenge, profile_traces, compare_rows
from inspection.paired_evidence import compare, source_alerts
from mouth import GROUPS
from depth_inputs import REF
from cast101 import sources

STEP = 0.16
BG = (19, 28, 34)
INK = (232, 235, 230)
COL = [(253, 172, 78), (49, 234, 216)]


def interval(z, A, B):
    cue = challenge(z["rgb"], STEP, z["opening_possible"], z["enamel_likely"])
    names = ["enamel", "opening", "whole"]
    hierarchy = source_alerts(
        cue.evidence,
        cue.missed,
        cue.status,
        {k: (z[k + "_likely"], z[k + "_possible"]) for k in names},
        STEP,
    )
    regions = {}
    for name, codes in {**GROUPS, "whole": tuple(range(1, 8))}.items():
        a, b = [np.isin(row["labels"], codes) for row in (A, B)]
        core, likely, possible = [
            z[name + "_" + m] for m in ["core", "likely", "possible"]
        ]
        v = compare(a, b, core, likely, possible)
        reason = None
        if name in ("upper_teeth", "lower_teeth", "enamel") and cue.status == "failed":
            reason = "unexplained enamel"
        if name in hierarchy and hierarchy[name]["blocked"]:
            reason = "exclusion challenged"
        if not core.any():
            reason = "no core"
        regions[name] = dict(
            **asdict(v),
            order=v.verdict(0.01),
            reason=reason,
            usable=v.verdict(0.01) if reason is None else "withheld"
        )
    return dict(cue=cue.status, alerts=hierarchy, regions=regions)


def neutral(z, test):
    if verify(test["live"])["sha"] != test["live_sha"]:
        raise ValueError("Check neutral")
    image = np.asarray(proof(test["live"]))
    h, w = z["rgb"].shape[:2]
    grid = z["affine"]
    x = (
        np.array(
            [
                [0.0, 0.0, 1.0],
                [0.0, h - 1.0, 1.0],
                [w - 1.0, 0.0, 1.0],
                [w - 1.0, h - 1.0, 1.0],
            ]
        )
        @ grid.T
    )
    if np.min(x) < 0 or np.any(x > np.array(image.shape[1::-1]) - 1):
        raise ValueError("Missing pixels in fixed neutral plane")
    return cv2.warpAffine(
        image, grid, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )


def projected_profiles(src, z, A, B, test):
    ref = neutral(z, test)
    traces = []
    scores = []
    y = (np.arange(ref.shape[0]) - src.anchor[1]) * STEP
    for v in (A, B):
        rows = profile_traces(ref, z["rgb"], v["rest"] > 0, v["part"] > 0, src.profile)
        traces.append(rows)
        report = {}
        for k, a, b in [
            ("upper", -13, 2),
            ("middle", 2, 17),
            ("lower", 17, 32),
            ("all", -13, 32),
        ]:
            use = (y >= a) & (y < b)
            coverage, stats = compare_rows(rows[:, use], STEP)
            report[k] = dict(coverage=coverage, **stats)
        scores.append(report)
    return ref, traces, scores


def panel(photo, base, test, desc):
    # The profiles were measured positive forward. Restore image orientation.
    w = photo.shape[1]
    img = Image.fromarray(photo).convert("RGB")
    draw = ImageDraw.Draw(img)
    for curve, color in zip((base, test), COL):
        for y, x in enumerate(curve):
            if np.isfinite(x):
                draw.line((int(x) - 1, y, int(x) + 1, y), fill=color)
    sheet = Image.new("RGB", (w, photo.shape[0] + 34), BG)
    sheet.paste(img)
    ImageDraw.Draw(sheet).text(
        (7, img.height + 4), desc, fill=INK, font=ImageFont.load_default(size=20)
    )
    return sheet


def plot(src, z, ref, traces, scores, display):
    out = []
    for i, img in enumerate([ref, z["rgb"]]):
        trace = [q[2 + i] for q in traces]
        if src.profile == -1:
            trace = [img.shape[1] - 1 - q for q in trace]
        key = "posed_offset" if i else "rest_offset"
        fmt = lambda row: (
            "%.2f" % row["all"][key]["rms"] if key in row["all"] else "n/a"
        )
        text = (
            ("Rest" if not i else src.action.upper())
            + "  /  "
            + src.bearing
            + "      RMS  "
            + "  to  ".join(map(fmt, scores))
            + " mm"
        )
        out.append(panel(img, *trace, text))
    display.append(out)


def contact(display, dest, names):
    size = display[0][0].size
    board = Image.new("RGB", (size[0] * 2 + 4, size[1] * len(display) + 44), BG)
    ink = ImageDraw.Draw(board)
    for j, k in enumerate(names):
        ink.text(
            (10 + 430 * j, 6), k, fill=COL[j], font=ImageFont.load_default(size=24)
        )
    for j, row in enumerate(display):
        for i, col in enumerate(row):
            board.paste(col, (i * (size[0] + 4), 44 + j * size[1]))
    board.save(dest, quality=95, subsampling=0)


def run(tag, source, prior, trial):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    d, f, db, views = load(source)
    before, after = views[valid(prior)], views[valid(trial)]
    links = read(REF)
    plates = {}
    display = []
    for a in db:
        for src in sources([a], links["records"]):
            k = src.bearing
            if k not in db[a]:
                continue
            z = db[a][k]
            if not np.array_equal(src.rgb, z["rgb"]) or src.plane.step != STEP:
                raise ValueError("Check registration")
            A, B = before[a, k], after[a, k]
            entry = interval(z, A, B)
            plates[a + "_" + k] = entry
            if src.profile:
                test = links["pairs"][k]["tests"]["neutral"]
                rest, traces, scores = projected_profiles(src, z, A, B, test)
                plot(src, z, rest, traces, scores, display)
                entry["profile"] = scores
                print(
                    a,
                    k,
                    [r["all"].get("posed_offset", {}).get("rms") for r in scores],
                    flush=True,
                )
    if len(plates) != len(before) or len(before) != len(after):
        raise ValueError("Missing plate")
    contact(display, out / "traces.jpg", [prior, trial])
    write(
        out / "bounds.json",
        dict(
            source=source,
            receipt=digest(OUT / source / "screens.json"),
            before=prior,
            after=trial,
            results=plates,
            seconds=round(monotonic() - start, 2),
        ),
    )
    print(tag, round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("source")
    cli.add_argument("prior")
    cli.add_argument("trial")
    run(**vars(cli.parse_args()))
