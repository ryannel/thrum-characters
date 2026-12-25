"""Screen repeated-camera edits against the upper arch and the requested action."""

from time import monotonic
import argparse
import cv2
import numpy as np
from PIL import Image, ImageDraw
from acquire110 import Case, CASES, LABELS
from cache100 import verify, digest, proof, write, valid, ROOT
from archive101 import CACHE, encoder, Sample
from fixed_skull import anchors, points
from vowel_check import register, texture, probe, compare, shifts, SIZES
from vowel_action import single
from vowel_matrix import judge
from inspection.aperture_conflict import classify
from inspection.expression_guard import response
from inspection.sam import stamp
from calibrate101 import restore
from ray_plot import label, BG, MUTED, AMBER, MINT, INK
from inspection.incisor_gap import sample
from inspection.incisal_edge import difference
from cross110 import CROSS, ARMS

OUT = ROOT / ".cache/review110"


def trace(c, method):
    controls = ("anchor", "smile")
    front = Case(c.actor, c.action)
    sources = [front.name(s) for s in (*controls, "prior")]
    test = [c.name(s) for s in (*controls, method)]
    result = response([single(k) for k in sources], [single(k) for k in test])
    result["captures"] = {k: verify(k)["sha"] for k in sources + test}
    return result


def gather(c, sensor, model, methods):
    mask, site = anchors(c.name("anchor"))
    smile = c.name("smile")
    ref = np.array(proof(smile))
    feats = points(smile)
    scale = ref.shape[1] / 2048.0
    center = site + [0.0, 34.0 * scale]
    origin = center - 0.5 * (np.asarray(SIZES) * scale - 1.0)
    crop = np.column_stack([np.eye(2) / scale, (0.5 - origin) / scale - 0.5])
    if (origin < 0).any() or np.any(
        origin + np.asarray(SIZES) * scale > ref.shape[1::-1]
    ):
        raise ValueError("Check crop")
    result = {}
    frames = {}
    for name in ("smile", *methods):
        key = c.name(name)
        sha = verify(key)["sha"]
        rgb = np.array(proof(key))
        if rgb.shape != ref.shape:
            raise ValueError("Check resolution")
        stat = register(feats, points(key), mask, site, scale)
        log = result[name] = dict(source=key, sha=sha, pose=stat)
        frame = frames[name] = dict(full=rgb)
        if name != "smile":
            log["action"] = trace(c, name)
        if not stat["reliable"]:
            print(c.key, name, "registration", stat["reason"], flush=True)
            continue
        M = np.asarray(stat["matrix"])
        full = cv2.warpAffine(rgb, M, rgb.shape[1::-1])
        log["texture"] = texture(ref, full, mask)
        T = crop @ np.vstack([M, [0.0, 0.0, 1.0]])
        pic = cv2.warpAffine(rgb, T, SIZES)
        shot = Sample("v" + stamp(pic)[:32], pic, None, sha, c.actor, c.view, c.action)
        g, heat, receipt = probe(sensor, model, shot)
        log.update(
            crop=T.tolist(),
            probe=receipt,
            area={k: int(p.likely.sum()) for k, p in g.items()},
        )
        top = g["upper_teeth"]
        low = g["lower_teeth"]
        between = (
            g["opening"].core & ~top.possible & ~low.possible & ~g["tongue"].possible
        )
        air = classify(pic, top.core, top.likely, between)
        frame.update(pic=pic, g=g, rays=air, heat=heat)
        # Native pixels normalised to a 2048-pixel parent width, not mm.
        if name == "smile":
            sec = np.flatnonzero(top.likely.any(0))
            if not len(sec):
                raise ValueError("No visible anchor")
            origin = np.array([np.median(sec), SIZES[1] / 2])
        else:
            log["tests"] = compare(frames["smile"]["rays"], air)
        log["chords_px"] = sample(
            top.likely, low.likely, origin, 1.0, radius=58.0, minimum=3.0
        ).report()
    shifts(result, frames)
    for first in methods:
        if "edge" not in frames[first]:
            continue
        result[first]["shared"] = {
            second: difference(
                frames["smile"]["edge"], frames[first]["edge"], frames[second]["edge"]
            )
            for second in methods
            if first != second and "edge" in frames[second]
        }
    # Estimate interactions only on the intersection of all four experimental
    # arms. Keep independent and paired reads for scenes with partial exposure.
    crossed = ("closed", "info", "recast", "both")
    if all("edge" in frames.get(k, {}) for k in crossed):
        fixed = frames["smile"]["edge"]
        edges = [frames[k]["edge"] for k in crossed]
        use = np.logical_and.reduce([k.valid for k in (fixed, *edges)])
        for k, edge in zip(crossed, edges, strict=True):
            z = difference(fixed, edge, *edges)
            if z["columns"]:
                d = np.abs(edge.y[use].astype(float) - fixed.y[use])
                z.update(mae=float(np.mean(d)), median_abs=float(np.median(d)))
            result[k]["common"] = z
    for k in methods:
        q = result[k]
        _, flags = judge(q)
        q["flags"] = flags
        print(
            c.key,
            k,
            flags,
            [(j, q.get("offset", {}).get(j)) for j in ("median", "p90", "columns")],
            q.get("chords_px", {}).get("gap"),
            flush=True,
        )
    return result, frames


def show(out, c, results, frames):
    w = 354
    board = Image.new("RGB", (w * len(frames) + 12, 1022), BG)
    ink = ImageDraw.Draw(board)
    label(ink, (12, 10), c.key.replace("_", "   /   ").upper(), 23, INK, True)
    base = frames["smile"]["edge"]
    for i, (tag, f) in enumerate(frames.items()):
        x = 9 + i * w
        log = results[tag]
        label(ink, (x, 51), tag.title(), 19, INK, True)
        thumb = Image.fromarray(f["full"]).resize((286, 358), Image.Resampling.LANCZOS)
        board.paste(thumb, (x + 30, 80))
        if "pic" not in f:
            label(ink, (x, 450), "Registration failed", 17, AMBER)
            continue
        z = f["pic"].copy()
        t = f["edge"]
        ix = np.flatnonzero(base.valid)
        for offset in (-1, 0, 1):
            z[base.y[ix] + offset, ix] = AMBER
        j = np.flatnonzero(t.valid)
        for offset in (-1, 0, 1):
            z[t.y[j] + offset, j] = MINT
        for y, pic in [(446, z), (682, f["heat"])]:
            board.paste(
                Image.fromarray(pic).resize((346, 231), Image.Resampling.LANCZOS),
                (x, y),
            )
        if i == 0:
            label(ink, (x + 2, 928), "Gold    /    Smile edge", 16, AMBER)
            label(ink, (x + 2, 954), "Teal    /    Current edge", 16, MINT)
            continue
        q = log["offset"]
        desc = (
            "%.1f px    over %d columns" % (q["median"], q["columns"])
            if q["eligible"]
            else "Edge uncertain"
        )
        label(ink, (x + 2, 928), desc, 16, INK)
        label(
            ink,
            (x + 2, 955),
            ", ".join(log["flags"]) or "Inspect",
            15,
            AMBER if log["flags"] else MINT,
        )
        g = log["chords_px"]
        label(
            ink,
            (x + 2, 981),
            (
                "Gap   %.1f px   over %.0f px" % (g["gap"], g["width"])
                if "gap" in g
                else "Gap unobserved"
            ),
            15,
            MUTED,
        )
    board.save(out / (c.key + ".jpg"), quality=96, subsampling=0)


def run(tag, methods=("prior",), cases=None):
    if cases is None:
        cases = [Case(*c) for c in CASES]
    out = OUT / valid(tag)
    out.mkdir()
    tick = monotonic()
    sensor = encoder()
    model = restore(sensor, CACHE / "readout2")
    records = {}
    for case in cases:
        row, imgs = gather(case, sensor, model, methods)
        records[case.key] = row
        show(out, case, row, imgs)
        print(case.key, round(monotonic() - tick, 2), flush=True)
    write(
        out / "edits.json",
        dict(
            sensor=sensor.version,
            model=digest(CACHE / "readout2/receipt.json"),
            results=records,
            methods=methods,
            seconds=round(monotonic() - tick, 2),
        ),
    )
    print(tag, round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument(
        "--methods",
        nargs="+",
        default=["prior"],
        choices=LABELS + ARMS + ("info", "still"),
    )
    cli.add_argument("--cross", action="store_true")
    args = cli.parse_args()
    if args.cross and not set(args.methods) <= {"prior", "info", "still", *ARMS}:
        cli.error("Use an angle method for all rows.")
    if not args.cross and not set(args.methods) <= set(LABELS):
        cli.error("Use only frontal methods.")
    if "prior" not in args.methods or len(set(args.methods)) != len(args.methods):
        cli.error("Include prior and avoid duplicate columns.")
    run(args.tag, args.methods, CROSS if args.cross else None)
