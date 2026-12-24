"""Source-only controls for the Nessa development captures. No Blender, no fit."""

import argparse
from functools import lru_cache
from time import monotonic
import cv2
import numpy as np
from PIL import Image, ImageDraw

from archive101 import CACHE
from target import read, write, HOME
from cache100 import verify, proof, valid, folder
from calipers import person
from targets100 import source
from face_angles import observed, bearings
from rotation_set import name
from harness.stage import apply, invert
from inspection.frame_evidence import Features, alignment, fixed_band, edge_difference
from inspection.records import checksum
from plates import label, BG, MINT, AMBER, INK, MUTED

MAINS = ("front", "low", "right45", "left", "right")
CHECK = ("front", "low", "right45")
STATES = ("smile", "ee", "aa", "bite", "labial")


@lru_cache(maxsize=12)
def points(key):
    # A content-keyed derived cache. Do not copy a descriptor table into git.
    stamp = verify(key)["sha"]
    dest = CACHE / "static_v2"
    dest.mkdir(exist_ok=True)
    file = dest / (stamp + ".npz")
    if not file.exists():
        r = Features.measure(np.asarray(proof(key)))
        with file.open("xb") as out:
            np.savez(out, xy=r.xy, desc=r.desc, source=stamp, opencv=cv2.__version__)
        write(file.with_suffix(".json"), dict(sha=checksum(file)))
    receipt = file.with_suffix(".json")
    if not receipt.exists() or read(receipt)["sha"] != checksum(file):
        raise ValueError("Missing or stale feature cache")
    with np.load(file, allow_pickle=False) as t:
        if str(t["source"]) != stamp or str(t["opencv"]) != cv2.__version__:
            raise ValueError("Check descriptor cache")
        return Features(t["xy"], t["desc"])


def anchors(ref):
    rgb, marks, _ = source(ref)
    h, w = rgb.shape[:2]
    base = person(ref, (w, h))
    unit = w / 2048.0
    radius = int(round(11 * unit))
    band = cv2.erode(base.astype("B"), np.ones((2 * radius + 1,) * 2, "B")).astype(bool)
    site = marks[[13, 14, 61, 291]].mean(0)
    y = int(min(marks[168, 1] + 250.0 * unit, site[1] - 180.0 * unit))
    band[y:] = False
    band[: int(150 * unit)] = False
    return band, site


def check(key, live, mask, site):
    p, q = points(key).mutual(points(live))
    x, y = p.astype(int).T
    sel = mask[y, x]
    p, q = p[sel], q[sel]
    z = mask.shape[1] / 2048.0
    info = alignment(p, q, site, cut=3 * z, min_span=110 * z)
    return dict(
        info,
        fixed=key,
        live=live,
        fixed_sha=verify(key)["sha"],
        live_sha=verify(live)["sha"],
        site=site.tolist(),
    )


def action_set(records):
    # 'observed' verifies provenance even on rejected exposures.
    frames = {a: observed(records, a) for a in STATES}
    root = HOME / valid(records)
    pairs = {}
    for k in bearings("smile", None, False):
        row = read(root / "training" / (name("smile", k) + ".json"))
        key, ref = row["key"], row["ref"]
        mask, site = anchors(ref)
        if k not in frames["smile"]:
            pairs[k] = dict(
                excluded=row["rejected"], rest_to_action=check(ref, key, mask, site)
            )
            front = frames["smile"]["front"]
            fg, w = anchors(front["ref"])
            pairs[k]["front_to_action"] = check(front["key"], key, fg, w)
            continue
        tests = dict(neutral=check(key, ref, mask, site))
        for a in STATES[1:]:
            if k in frames[a]:
                if frames[a][k]["ref"] != ref:
                    raise ValueError("Different rest exposures")
                tests[a] = check(key, frames[a][k]["key"], mask, site)
        pairs[k] = dict(
            view=k,
            tests=tests,
            nominal_pitch=float(row["pitch"]),
            neutral_marks=checksum(folder(ref) / "features.npz"),
            foreground=checksum(folder(ref) / "outline.npz"),
        )
        if tests["neutral"]["reliable"]:
            new = invert(np.asarray(tests["neutral"]["matrix"]))
            old = np.asarray(row["warp"])
            delta = apply(new, site) - apply(old, site)
            pairs[k]["warp_delta_px"] = delta.tolist()
        print(
            k,
            [
                (a, x.get("inliers", 0), x.get("held_inliers", 0), x["reliable"])
                for a, x in tests.items()
            ],
            flush=True,
        )
    return pairs, frames


def band_entry(view, k, record, base):
    # Both samples use the same local columns in the fixed *smile*. The
    # lateral locations can sample different materials at steep yaw.
    ref = base["smile"][view]
    row = base[k][view]
    _, smile, _ = source(ref["key"])
    center = smile[13]
    site = np.rint(center).astype(int)
    p = record["nominal_pitch"]
    size = np.rint(np.array([53, 26]) / p).astype(int)
    origin = site - np.rint(size * [0.5, 0.24]).astype(int)
    alt = {}
    if k == "smile":
        M = np.eye(2, 3)
    else:
        t = record["tests"][k]
        if not t["reliable"]:
            return dict(reason="registration"), None
        M = np.asarray(t["matrix"])
        alt["translation"] = np.column_stack(
            [np.eye(2), np.asarray(t["translation_only_px"])]
        )
        alt["identity"] = np.eye(2, 3)
        B = np.vstack([np.asarray(row["warp"]), [0, 0, 1]])
        alt["old"] = invert(np.asarray(ref["warp"])) @ B
    rgb = np.asarray(proof(row["key"]))

    def crop(mat):
        A = mat.copy()
        A[:, 2] -= origin
        return cv2.warpAffine(rgb, A, tuple(size))

    def measure(A):
        tile = crop(A)
        obs = fixed_band(tile, site - origin, p)
        return tile, obs

    tile, hits = measure(M)
    readings = {j: measure(T)[1] for j, T in alt.items()}
    for w in [1.8, 3.8]:
        readings["width" + str(w)] = fixed_band(tile, site - origin, p, width_mm=w)
    out = dict(sha=row["sha"], origin=origin.tolist(), hits=hits, repeat=readings)
    return out, Image.fromarray(tile)


def board(path, panels, report):
    w, h = 363, 178
    canvas = Image.new("RGB", (w * len(STATES) + 14, len(CHECK) * (h + 44) + 57), BG)
    d = ImageDraw.Draw(canvas)
    for i, k in enumerate(STATES):
        label(
            d,
            (10 + i * w, 9),
            ["Smile   /   fixed", "EE", "AA", "Bite", "Lip contact"][i],
            21,
            INK,
            True,
        )
    for j, key in enumerate(CHECK):
        top = 49 + j * (h + 44)
        label(
            d,
            (10, top),
            key + "   /   original pixels, upper-head registration",
            16,
            MUTED,
        )
        bas = report[key]["smile"]
        for i, k in enumerate(STATES):
            cell = panels[key, k]
            if cell is None:
                continue
            im = cell.copy()
            pen = ImageDraw.Draw(im)
            rec = report[key][k]
            if all(g["edge"] is not None for g in bas["hits"]):
                y = round(np.mean([g["edge"] for g in bas["hits"]]))
                for l, r in [(0.04, 0.31), (0.69, 0.96)]:
                    pen.line((im.width * l, y, im.width * r, y), fill=MINT, width=2)
            for x in rec["hits"]:
                if x["edge"] is not None:
                    pen.line(
                        (x["x"] - x["half"], x["edge"], x["x"] + x["half"], x["edge"]),
                        fill=MINT if k == "smile" else AMBER,
                        width=2,
                    )
            measure = rec["test"]
            text = (
                f'{measure["delta_px"]:+.1f} px'
                if measure["status"] in ("within", "drift")
                else "weak"
            )
            if i:
                pen.rounded_rectangle((7, 6, 97, 30), radius=4, fill=BG)
                label(pen, (12, 6), text, 16, AMBER, True)
            canvas.paste(
                im.resize((w - 3, h - 2), Image.Resampling.LANCZOS),
                (8 + i * w, top + 24),
            )
    canvas.save(path, quality=97, subsampling=0)


def run(tag, records="angles"):
    start = monotonic()
    out = CACHE / valid(tag)
    out.mkdir()
    pairs, frames = action_set(records)
    panels = {}
    report = {}
    for key in CHECK:
        report[key] = {}
        for k in STATES:
            obs, panel = band_entry(key, k, pairs[key], frames)
            panels[key, k] = panel
            report[key][k] = obs
            if panel is not None:
                obs["test"] = (
                    dict(status="reference")
                    if k == "smile"
                    else edge_difference(
                        report[key]["smile"],
                        obs,
                        pairs[key]["tests"][k],
                        pairs[key]["nominal_pitch"],
                    )
                )
                print(
                    key,
                    k,
                    obs["test"]["status"],
                    round(obs["test"].get("delta_px", 0), 1),
                )
    board(out / "registered.jpg", panels, report)
    write(
        out / "pairs.json",
        dict(
            version=2,
            records=records,
            opencv=cv2.__version__,
            cameras=checksum(HOME / records / "cameras.json"),
            pairs=pairs,
            edges=report,
            seconds=round(monotonic() - start, 2),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--records", default="angles")
    run(**vars(cli.parse_args()))
