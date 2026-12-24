"""Adapt the checked study-80 turnaround to the frozen detail transfer.

Every job runs locally. No changes to the archive. A single portrait supplies
an uncorroborated control, independently of the registered two-image test.
"""

import argparse
import time
import json
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image
from micro100 import (
    ROOT,
    REVIEW,
    valid,
    read,
    digest,
    IPD,
    SIZE,
    PITCH,
    GROUPS,
    REGIONS,
    inspect_pair,
    skin_domain,
    gallery,
)
from harness.observe import detect, FACE, WEIGHTS
from harness.furrows import lines
from harness.dermis import parameters, populate, smooth, scale
from cache100 import write


def source(who):
    if who not in sum(GROUPS.values(), ()):
        raise ValueError("Select an archived subject")
    original = ROOT / "sources" / who / "front.png"
    base = ROOT / ".cache/surface80/sheets" / who / "137-bare" / "colour"
    photo = base / "sheet.jpg"
    record = read(base / "sheet.json")
    screen = read(base / "review.json")
    expected = {"front.png": digest(original)}
    if (base / "illumination.json").is_file():
        if read(base / "illumination.json")["inputs"] != expected:
            raise ValueError("Changed original portrait")
        expected = {"illumination.png": digest(base / "illumination.png")}
    if record["inputs"] != expected or screen["portrait"] != next(
        iter(expected.values())
    ):
        raise ValueError(f"Different turnaround conditioning for {who}")
    if not screen["sha256"] == digest(photo) == record["sha256"] or screen["blocked"]:
        raise ValueError("Unreviewed or modified turnaround")
    if screen["poseDiagnostics"]["cells"][0]["name"] != "front":
        raise ValueError("Incorrect front cell")
    cell = screen["cells"][0]
    if cell["heads"] != 1 or cell["clipped"]:
        raise ValueError("Clipped portrait")
    return original, photo, tuple(cell["crop"])


def measure(rgb, sha, crop):
    job = dict(file=sha, window=list(crop), detector=WEIGHTS[FACE])
    side = REVIEW / "landmarks" / (sha + "-" + "_".join(map(str, crop)) + ".json")
    if not side.is_file():
        result = detect(FACE, rgb)
        if len(result.face_landmarks) != 1:
            raise ValueError("Expected one frontal portrait")
        m = (
            np.array([(p.x, p.y) for p in result.face_landmarks[0]]) * rgb.shape[1::-1]
            - 0.5
        )
        write(side, dict(job=job, marks=m.tolist()))
    info = read(side)
    if info["job"] != job or np.shape(info["marks"]) != (478, 2):
        raise ValueError("Unexpected landmark record")
    return np.array(info["marks"])


@lru_cache(maxsize=2)
def archived(who, original):
    front, turn, crop = source(who)
    path = front if original else turn
    with Image.open(path) as im:
        if original:
            crop = (0, 0, *im.size)
        image = np.array(im.crop(crop).convert("RGB"))
    sha = digest(path)
    pts = measure(image, sha, crop)
    v = pts[473] - pts[468]
    M = np.array([[v[0], v[1]], [-v[1], v[0]]]) * IPD / (v @ v)
    H = np.column_stack(
        [M, np.array(SIZE) * [0.5, 0.408] - M @ pts[[468, 473]].mean(0)]
    )
    rgb = cv2.warpAffine(image, H, SIZE, flags=cv2.INTER_CUBIC)
    return dict(
        image=Image.fromarray(rgb),
        points=pts @ M.T + H[:, 2],
        M=H,
        source=sha,
        ipd=np.linalg.norm(v),
        crop=crop,
        grey=cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f"),
    )


def single(f):
    rgb = np.array(f["image"])
    domain = skin_domain(f["points"], f["grey"].shape)
    spec = parameters(rgb, f["points"], domain, PITCH)
    pores, stats = populate(spec, domain, PITCH)
    raw = lines(rgb, domain > 0.14, PITCH, scales=(0.16, 0.27, 0.46), slope=0.35)
    prior = (
        0.63 * raw * (1 + 0.56 * spec["coherence"]) * domain * (1 - 0.9 * spec["lips"])
        + spec["mouth"]
    )
    prior = (prior - smooth(prior.astype("f"), 0.84 / PITCH)) * domain
    result = scale(prior.astype("f"), pores.shape[::-1]) + pores
    return result, dict(
        pores=stats, p999_um=float(np.quantile(np.abs(result), 0.999) * 1000)
    )


def light(height, xsign):
    gy, gx = np.gradient(height, PITCH / 2)
    a = (xsign * 0.87 * gx + 0.26 * gy + 0.385) / np.sqrt(1 + gx * gx + gy * gy)
    return Image.fromarray(np.uint8(255 * np.clip(0.27 + a * 0.80, 0, 1))).convert(
        "RGB"
    )


def review(who, out):
    t = time.monotonic()
    head = archived(who, True)
    base, stats = single(head)
    edit = archived(who, False)
    _, rec, data = inspect_pair(who, True, source=archived)
    z = data["pores"] + scale(
        data["height"] + data["inferred"], data["pores"].shape[::-1]
    )
    rows = []
    for i in REGIONS.values():
        u, v = np.rint(head["points"][i]).astype(int)
        x, y = np.rint(edit["points"][i]).astype(int)

        def patch(a, b):
            return np.s_[b * 2 - 87 : b * 2 + 87, a * 2 - 135 : a * 2 + 135]

        rows.append(
            [
                head["image"].crop((u - 67, v - 43, u + 68, v + 44)).resize((270, 174)),
                light(base[patch(u, v)], -1),
                edit["image"].crop((x - 67, y - 43, x + 68, y + 44)).resize((270, 174)),
                light(z[patch(x, y)], -1),
                light(z[patch(x, y)], 1),
            ]
        )
    gallery(
        rows,
        ["Archive", "Single", "Turnaround", "Paired", "Reverse light"],
        who.title(),
        out / (who + ".jpg"),
    )
    rec.update(single=stats, crop=edit["crop"], elapsed=round(time.monotonic() - t, 3))
    return rec


def run(phase, label):
    out = REVIEW / valid(label)
    out.mkdir(exist_ok=True)
    records = {}
    for who in GROUPS[phase]:
        r = review(who, out)
        records[who] = r
        print(who, r["used"], r[r["used"]]["corr"], r["elapsed"], flush=True)
    (out / (phase + ".json")).write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=list(GROUPS))
    cli.add_argument("--label", required=True)
    run(**vars(cli.parse_args()))
