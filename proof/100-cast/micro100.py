"""Paired frontal microrelief diagnostics and material-space height capture.

Use the low frequency landmark / Farneback registration from frequency.py,
then ask whether the same skin features can still be found in both images.
"""

import argparse
import time
import os
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw
from cache100 import ROOT, REVIEW, photo, digest, read, valid
from frequency import SIZE, IPD, warp, remap, contrast, plate
from harness.microrelief import paired, supported_warp, correlation
from harness.dermis import parameters, populate, scale, smooth
from base import ramp

DEV = ("orla", "mara", "ren", "arun", "ivar")
TEST = ("sanaa", "lev")
IPD_MM = 62.418
PITCH = IPD_MM / IPD
GROUPS = {"dev": DEV, "test": TEST}


def current():
    subject = valid(os.environ["THRUM_SCULPT_SET"])
    record = read(ROOT / ".cache/sculpt98" / subject / "selection.json")
    if record["id"] != subject or subject in (*DEV, *TEST):
        raise ValueError("Check current study selection")
    return subject, record["portraits"]


REGIONS = {
    "glabella": 9,
    "forehead": 151,
    "crow": 348,
    "cheek": 280,
    "lid": 119,
    "lip": 17,
}


def reference(who, original):
    if who not in (*DEV, *TEST):
        name, selection = current()
        if who != name:
            raise ValueError("Unexpected subject")
        key = selection["design" if original else "rest"]
        return dict(plate(key), source=digest(photo(key)))
    src = ROOT / "sources" / who / ("concept.png" if original else "front.png")
    if not src.is_file() or not src.with_suffix(".points.json").is_file():
        raise ValueError(
            f"No paired loose plates for {who}. Use atlas100.py for registered turnarounds."
        )
    data = read(src.with_suffix(".points.json"))
    if data["sha256"] != digest(src):
        raise ValueError(f"Stale marks {who} {src.stem}")
    pts = np.array(data["points"])[:, :2]
    v = pts[473] - pts[468]
    M = np.array([[v[0], v[1]], [-v[1], v[0]]]) * IPD / (v @ v)
    H = np.column_stack(
        [M, np.array(SIZE) * [0.5, 0.408] - M @ pts[[468, 473]].mean(0)]
    )
    with Image.open(src) as fp:
        rgb = cv2.warpAffine(
            np.array(fp.convert("RGB")), H, SIZE, flags=cv2.INTER_CUBIC
        )
    return dict(
        image=Image.fromarray(rgb),
        points=pts @ M.T + H[:, 2],
        M=H,
        source=data["sha256"],
        ipd=np.linalg.norm(v),
        grey=cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f"),
    )


def skin_domain(pts, shape):
    """Interior of the mapped face chart. Fade away at anatomical openings."""
    a = np.zeros(shape, dtype="u1")

    def fill(ids, value):
        xy = np.rint(pts[ids]).astype("i")
        cv2.fillConvexPoly(a, cv2.convexHull(xy), value)

    fill(slice(0, 468), 1)
    for ids in (
        [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
        [
            362,
            398,
            384,
            385,
            386,
            387,
            388,
            466,
            263,
            249,
            390,
            373,
            374,
            380,
            381,
            382,
        ],
        [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
        [336, 296, 334, 293, 300, 276, 283, 282, 295, 285],
        [
            78,
            191,
            80,
            81,
            82,
            13,
            312,
            311,
            310,
            415,
            308,
            324,
            318,
            402,
            317,
            14,
            87,
            178,
            88,
            95,
        ],
        [98, 60, 75, 97, 2, 326, 305, 290, 327, 1],
    ):
        fill(ids, 0)
    d = cv2.distanceTransform(a, cv2.DIST_L2, 5) * PITCH
    return ramp(0.75, 2.4, d).astype("f")


def report(before, after, domain):
    fine = domain > 0.95
    bands = [
        contrast(cv2.cvtColor(q, cv2.COLOR_RGB2GRAY).astype("f"))
        for q in (before, after)
    ]
    return dict(
        corr=[
            round(correlation(a, b, fine), 4)
            for a, b in zip(*[np.moveaxis(q, 2, 0) for q in bands])
        ],
        shifted=[
            round(correlation(a, np.roll(b, 20, axis=1), fine), 4)
            for a, b in zip(*[np.moveaxis(q, 2, 0) for q in bands])
        ],
    )


def inspect_pair(who, detail=False, source=reference):
    t = time.monotonic()
    edit, hero = source(who, False), source(who, True)
    p = warp(edit, hero)
    x, y = np.array(edit["image"]), np.array(hero["image"])
    q, c = supported_warp(edit["grey"], remap(hero["grey"], p), PITCH)
    b = remap(y, remap(p, q))
    domain = skin_domain(edit["points"], c.shape)
    chosen = report(x, b, domain)
    old = report(x, remap(y, p), domain)
    accept = chosen["corr"][1] > old["corr"][1] + 0.002
    if not accept:
        b = remap(y, p)
    height, details = paired(x, b, PITCH, domain > 0.14, c)
    height *= domain
    stats = dict(
        parent=[edit["source"], hero["source"]],
        IPD_px=[edit["ipd"], hero["ipd"]],
        prior=old,
        refined=chosen,
        used="refined" if accept else "prior",
    )
    rows = []
    info = {}
    for name, i in REGIONS.items():
        u, v = np.rint(edit["points"][i]).astype(int)
        area = np.s_[v - 79 : v + 79, u - 114 : u + 114]
        if min(u - 114, v - 79) < 0 or min(SIZE[0] - u - 114, SIZE[1] - v - 79) < 0:
            raise ValueError(f"Outside image at {name}")

        def heat(f, scale, bias=0.5):
            return Image.fromarray(
                np.uint8(255 * np.clip(bias + scale * f[area], 0, 1))
            ).convert("RGB")

        rows.append(
            [Image.fromarray(arr[area]) for arr in (b, x)]
            + [
                heat(details["stable"] * domain, 1, 0),
                heat(details["primary"], 6),
                heat(height, 6),
            ]
        )
        info[name] = dict(
            rms_um=round(1000 * float(np.sqrt(np.mean(height[area] ** 2))), 3),
            low_um=round(float(np.quantile(height[area], 0.005)) * 1000, 3),
            agree=round(float(np.mean(details["agreement"][area] > 0.5)), 3),
        )
    stats.update(sites=info, seconds=round(time.monotonic() - t, 3))
    arrays = dict(
        height=height,
        confidence=details["stable"],
        domain=domain,
        points=edit["points"],
        M=edit["M"],
        pitch=PITCH,
    )
    if detail:
        spec = parameters(b, edit["points"], domain, PITCH)
        pores, stats["pores"] = populate(spec, domain, PITCH)
        # Separate repeated crease positions and the prior suggested by the original.
        # A weak directional prior recovered in the edit may fill a region
        # obscured in the original (e.g. brows or stubble).
        line = 0.63 * details["other"] + 0.52 * details["primary"]
        age = 1.0 + 0.56 * spec["coherence"]
        inferred = (
            line
            * age
            * domain
            * (1 - details["agreement"] * 0.82)
            * (1 - 0.9 * spec["lips"])
            + spec["mouth"]
        )
        inferred -= smooth(inferred.astype("f"), 0.84 / PITCH)
        inferred = inferred.astype("f") * domain
        stacks = [scale(z, pores.shape[::-1]) for z in [height, inferred]]
        all_high = pores + stacks[0] + stacks[1]
        stats["p999_um"] = float(np.quantile(np.abs(all_high) * 1000, 0.999))
        arrays.update(
            pores=pores, inferred=inferred, lip=spec["lips"], mouth=spec["mouth"]
        )
        rows = []
        for i in REGIONS.values():
            u, v = np.rint(edit["points"][i]).astype(int) * 2
            area = np.s_[v - 101 : v + 101, u - 147 : u + 147]
            modes = []
            for z in (stacks[0], stacks[1], pores, all_high):
                gy, gx = np.gradient(z[area], PITCH / 2)
                light = (-0.87 * gx + 0.26 * gy + 0.385) / np.sqrt(
                    1 + gx * gx + gy * gy
                )
                modes.append(
                    Image.fromarray(
                        np.uint8(255 * np.clip(0.27 + light * 0.80, 0, 1))
                    ).convert("RGB")
                )
            rows.append(modes)
    stats["seconds"] = round(time.monotonic() - t, 3)
    return rows, stats, arrays


def gallery(rows, labels, name, path):
    w, h = rows[0][0].size
    dst = Image.new(
        "RGB", ((w + 5) * len(labels) + 1, 37 + (h + 3) * len(rows)), (26, 35, 42)
    )
    draw = ImageDraw.Draw(dst)
    for k, item in enumerate(labels):
        draw.text(
            (k * (w + 5) + 4, 10),
            item if k else f"{name}   /   {item}",
            fill=(235, 235, 230),
            font_size=15,
        )
    for j, row in enumerate(rows):
        for i, p in enumerate(row):
            dst.paste(p, (i * (w + 5) + 3, 35 + j * (h + 3)))
    dst.save(path, quality=95, subsampling=0)


def run(phase, label, detail=False):
    valid(label)
    out = REVIEW / label
    out.mkdir(exist_ok=True)
    records = {}
    people = (current()[0],) if phase == "current" else GROUPS[phase]
    for who in people:
        rows, s, arrays = inspect_pair(who, detail)
        gallery(
            rows,
            ["Supported", "Estimated lines", "Pores", "Combined"]
            if detail
            else [
                "Original",
                "Edit",
                "Local agreement",
                "Single view",
                "Supported relief",
            ],
            who.title(),
            out / (who + ".jpg"),
        )
        records[who] = s
        if phase == "current":
            path = out / (who + ".npz")
            np.savez_compressed(path, **arrays)
            s["arrays"] = digest(path)
        print(
            who,
            s["prior"]["corr"],
            s["refined"]["corr"],
            s["refined"]["shifted"],
            s["seconds"],
            flush=True,
        )
    (out / (phase + ".json")).write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=[*GROUPS, "current"])
    cli.add_argument("--label", required=True)
    cli.add_argument("--detail", action="store_true")
    run(**vars(cli.parse_args()))
