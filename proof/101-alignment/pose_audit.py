"""Audit repeated upper-incisor observations under a moving perspective camera."""

import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from inspection.rigid_drift import Head, assess
from inspection.records import Record, contract, checksum, signature
from inspection.frame_evidence import estimate
from harness.stage import invert, apply
from cache100 import valid, verify, ROOT, proof
from target import write, HOME, SUBJECT
from plates import label, INK, BG, AMBER, MINT, MUTED
from fixed_skull import points, anchors, read, CACHE, source
from outline_run import calibration
from registered import performance
from raster import raster
from time import monotonic


def sampled(cam, Q):
    p = cam.project(Q.action)
    h, b, z = raster(p, Q.tri, *[int(j) for j in cam.size])
    d = Q.tri[Q.part == 5]
    # Only use a depth on the anterior rigid arch. Its image coordinates
    # and the shape of the teeth do not supply a correspondence.
    leg = cam.project(Q.action[np.unique(d)])
    ref = leg[:, 2].max() - 1.0
    return z, ref


def matches(skull, n, k):
    note = skull["pairs"][n]
    tests = note["tests"]
    tr = tests[k]
    prev = tests["neutral"]
    warp = np.asarray(prev["matrix"])
    if (
        not prev["reliable"]
        or not tr["reliable"]
        or prev["fixed"] != tr["fixed"]
        or skull["edges"][n][k]["test"]["status"] not in ("drift", "within")
    ):
        raise ValueError("Check registration")
    for row in (prev, tr):
        for key in ("fixed", "live"):
            if verify(row[key])["sha"] != row[key + "_sha"]:
                raise ValueError("Stale source")
    mask, _ = anchors(prev["live"])
    p, q = points(tr["fixed"]).mutual(points(tr["live"]))
    x, y = p.astype(int).T
    ids = mask[y, x]
    p, q = p[ids], q[ids]
    _, ix = np.unique(np.rint(p / 3).astype(int), axis=0, return_index=True)
    p, q = p[ix], q[ix]
    post = np.asarray(tr["matrix"])
    q = apply(post, q)
    fit = np.linalg.norm(q - p, axis=1) < 3 * mask.shape[1] / 2048
    test = np.arange(len(p)) % 4 == 0
    base = skull["edges"][n]["smile"]
    other = skull["edges"][n][k]
    ask = np.asarray([[a["x"], a["edge"]] for a in base["hits"]]) + base["origin"]
    change = np.mean(
        [v["edge"] - b["edge"] for v, b in zip(other["hits"], base["hits"])]
    )
    if len(p) != tr["distinct"] or test.sum() != tr["tested"]:
        raise ValueError("Check spatial partition")
    return p, q, fit & ~test, test, ask, change, warp, post


def lift(cam, track, z, ref, depth=0.0, scale=1.0):
    p, q, train, test, ask, change, warp, post = track
    pts = apply(invert(warp), p)
    x, y = np.rint(pts).astype(int).T
    safe = (x >= 0) & (y >= 0) & (x < z.shape[1]) & (y < z.shape[0])
    zz = np.full(len(p), -1.0e4)
    zz[safe] = z[y[safe], x[safe]]
    valid = zz > -999
    test = test & valid
    train = train & valid
    if sum(train) < 8 or sum(test) < 4:
        raise ValueError("Weak spatial support")
    zz[~valid] = 0.0
    zz = ref + scale * (zz - ref)
    src = cam.back(np.c_[pts, zz])
    query = cam.back(np.c_[apply(invert(warp), ask), np.full(len(ask), ref + depth)])
    return src, query, train, test


def study(cam, track, z, ref, depth=0.0, scale=1.0, zoom=False):
    p, q, _, _, ask, change, warp, post = track
    src, query, train, test = lift(cam, track, z, ref, depth, scale)
    a = Head(cam, warp, src, q, query, train, test, change, zoom=zoom, post=post)
    free = a.solve()
    fixed = a.solve(True)
    return dict(
        depth=depth,
        scale=scale,
        zoom=zoom,
        train=int(sum(train)),
        test=int(sum(test)),
        drift=float(change),
        free=free,
        fixed=fixed,
    )


def control(cam, track, z, ref):
    p, _, _, _, ask, _, warp, _ = track
    src, query, train, test = lift(cam, track, z, ref)
    pivot = src[train].mean(axis=0)
    # Independent forward projection, then the original upper-head
    # similarity. No query teeth enter the registration or free 3D solve.
    turn = Rotation.from_euler("xy", [2.8, -1.7], degrees=True).as_matrix()

    def photo(v):
        w = (v - pivot) @ cam.R.T
        w = w @ turn.T + np.array([0.56, -0.92, 8.5])
        return apply(warp, cam.project(w @ cam.R + pivot)[:, :2])

    raw = photo(src)
    post = estimate(p[train], raw[train])
    q = apply(post, raw)
    target = apply(post, photo(query))
    shift = float(np.mean(target[:, 1] - ask[:, 1]))
    a = Head(cam, warp, src, q, query, train, test, shift, post=post)
    free = a.solve()
    fixed = a.solve(True)
    corrupt = Head(cam, warp, src, q, query, train, test, shift - 25.0, post=post)
    wrong = corrupt.solve(True)
    ideal = dict(
        free=free,
        fixed=fixed,
        drift=shift,
        train=int(train.sum()),
        test=int(test.sum()),
    )
    miss = dict(ideal, fixed=wrong, drift=shift - 25.0)
    return dict(
        truth=shift,
        free=free,
        fixed=fixed,
        wrong=wrong,
        same=assess([ideal], minimum=6),
        injected=assess([miss], minimum=6),
    )


VARY = [(0.0, 1.0), (-16.0, 0.6), (12.0, 0.6), (-16.0, 1.3), (12.0, 1.3)]


def explore(pose, skull, cal):
    for n in ("low", "front"):
        trials = {
            k: matches(skull, n, k)
            for k, p in skull["edges"][n].items()
            if p["test"]["status"] in ("within", "drift")
        }
        grids = {k: {} for k in trials}
        controls = {}
        for mode, cs in cal.items():
            cam = cs[n]
            z, ref = sampled(cam, pose)
            for k, track in trials.items():
                if mode == "recorded":
                    controls[k] = control(cam, track, z, ref)
                grids[k][mode] = [
                    study(cam, track, z, ref, d, s, zoom)
                    for zoom in (False, True)
                    for d, s in VARY
                ]
        for k, r in grids.items():
            summary = assess([row for rows in r.values() for row in rows])
            print(
                n,
                k,
                summary["status"],
                *[
                    np.round(summary[q], 2).tolist()
                    for q in ("shift", "baseline", "forced")
                ],
                "controls",
                *[controls[k][a]["status"] for a in ("same", "injected")]
            )
            yield n, k, dict(trials=r, summary=summary, control=controls[k])


def panel(skull, n, k, rec):
    baseline = rec["trials"]["recorded"][0]
    observed = baseline["drift"]
    fit = baseline["free"]
    test = baseline["fixed"]
    summary = rec["summary"]
    control = rec["control"]
    canvas = Image.new("RGB", (1160, 528), BG)
    b = ImageDraw.Draw(canvas)
    label(
        b,
        (14, 12),
        k.upper()
        + "    /    "
        + ("From below" if n == "low" else "Front")
        + "    /    Upper incisors",
        23,
        INK,
        True,
    )
    label(
        b,
        (927, 12),
        summary["status"].title(),
        22,
        MINT if summary["status"] == "compatible" else AMBER,
        True,
    )
    capture = skull["pairs"][n]["tests"][k]
    e = skull["edges"][n]["smile"]
    w, h = np.rint(np.array([53, 26]) / skull["pairs"][n]["nominal_pitch"]).astype(int)
    for i, (tag, title, color, delta) in enumerate(
        [
            ("fixed", "Smile", MUTED, 0.0),
            ("live", "Rigid prediction", MINT, fit["px"]),
            ("live", "Observed edge", AMBER, observed),
        ]
    ):
        key = capture[tag]
        rgb = np.asarray(proof(key))
        a = np.eye(2, 3) if not i else np.array(capture["matrix"])
        a[:, 2] -= e["origin"]
        tile = Image.fromarray(cv2.warpAffine(rgb, a, (int(w), int(h)))).resize(
            (374, 184), Image.Resampling.LANCZOS
        )
        pen = ImageDraw.Draw(tile)
        for j, site in enumerate(e["hits"]):
            x0 = round((site["x"] - site["half"]) * 374 / w)
            x1 = round((site["x"] + site["half"]) * 374 / w)
            y = (
                skull["edges"][n][k]["hits"][j]["edge"]
                if i == 2
                else site["edge"] + delta
            )
            y = round((y + 0.5) * 184 / h - 0.5)
            pen.line((x0, y, x1, y), fill=color, width=2)
        x = 12 + 381 * i
        canvas.paste(tile, (x, 81))
        label(b, (x, 52), title, 18, color, True)
        label(b, (x + 266, 52), ("%+.1f px" % delta), 17, color)
    label(b, (14, 284), "Camera fit", 17, MUTED)
    label(b, (333, 284), "Turn", 17, MUTED)
    label(b, (493, 284), "Training error", 17, MUTED)
    label(b, (704, 284), "Test error", 17, MUTED)
    label(b, (910, 284), "Test within 3 px", 17, MUTED)
    for j, (r, title, c) in enumerate(
        [(fit, "Upper head only", MINT), (test, "Force the tooth shift", AMBER)]
    ):
        y = 316 + 35 * j
        for x, t in [
            (14, title),
            (333, "%.2f°" % r["angle"]),
            (493, "%.2f px" % r["fit"]),
            (704, "%.2f px" % r["held"]),
            (910, "%d / %d" % (r["verified"], baseline["test"])),
        ]:
            label(b, (x, y), t, 19, c, True)
    label(
        b,
        (14, 400),
        "50 camera and depth trials     /     Free edge prediction   %+.2f to %+.2f px"
        % tuple(summary["shift"]),
        18,
        INK,
        True,
    )
    label(
        b,
        (14, 435),
        "Withheld marks    /    Median error range    %.2f – %.2f px    ·    forced    %.2f – %.2f px"
        % (*summary["baseline"], *summary["forced"]),
        17,
        MUTED,
    )
    label(
        b,
        (14, 476),
        "Known turn    /    %+.2f px expected     %+.2f px recovered    ·    injected −25 px    %s"
        % (control["truth"], control["free"]["px"], control["injected"]["status"]),
        17,
        INK,
    )
    label(
        b,
        (14, 502),
        "Native pixels after upper-head registration. The two middle and right crops have identical underlying pixels.",
        15,
        MUTED,
    )
    return canvas


def run(
    tag,
    master="contour3",
    source="skullcheck3",
    calibration_tag="origin2",
    level=1,
    gate=False,
):
    start = monotonic()
    out = CACHE / valid(tag)
    src = CACHE / valid(source) / "pairs.json"
    skull = read(src)
    info, cal = calibration(calibration_tag)
    if (
        skull["version"] != 2
        or skull["cameras"] != checksum(HOME / valid(skull["records"]) / "cameras.json")
        or skull["opencv"] != cv2.__version__
        or info["actor"].lower() != SUBJECT.stem.lower()
        or set(cal) != {"recorded", "neutral", "shared", "individual", "combined"}
    ):
        raise ValueError("Check input registration")
    _, pose = next(performance(master, ["smile"], level))
    here = Path(__file__)
    root = ROOT / "pipeline/inspection"
    code = contract(
        [
            here,
            here.with_name("fixed_skull.py"),
            here.with_name("registered.py"),
            here.with_name("outline_run.py"),
            root / "rigid_drift.py",
            root / "frame_evidence.py",
            ROOT / "pipeline/harness/stage.py",
        ]
    )
    book = Record(SUBJECT.stem, master, pose.sha, "fit", "drift", code)
    params = dict(
        evidence=checksum(src),
        lenses=signature(info["calibration"]),
        level=level,
        vary=VARY,
    )
    out.mkdir()
    data = {}
    flags = {}
    for n, k, rec in explore(pose, skull, cal):
        fn = k + "_" + n + ".jpg"
        case = book.case(k, n, params, plate=fn)
        data[case] = rec
        result = rec["summary"]
        control = rec["control"]
        base = rec["trials"]["recorded"][0]
        if (
            control["same"]["status"] != "compatible"
            or control["injected"]["status"] != "conflict"
        ):
            raise ValueError("Failed known pose or perturbation")
        if result["status"] != "compatible":
            flags[case] = result["status"]
        verdict = dict(
            weak="weak", compatible="close", conflict="failed", ambiguous="inspect"
        )[result["status"]]
        for zone, key, v in [
            ("free", "drift", result["least_difference"]),
            ("free", "held", base["free"]["held"]),
            ("forced", "held", base["fixed"]["held"]),
            ("control", "truth", abs(control["free"]["px"] - control["truth"])),
        ]:
            status = (
                verdict
                if key == "drift"
                else ("close" if key == "truth" else "inspect")
            )
            book.add(
                case,
                zone,
                key,
                status,
                "px",
                error=None if status == "weak" else v,
                tolerance=0.25,
                details=result,
            )
        panel(skull, n, k, rec).save(out / fn, quality=96, subsampling=0)
    if not data:
        raise ValueError("No complete probes")
    seconds = round(monotonic() - start, 2)
    write(
        out / "drift.json", dict(inputs=params, flags=flags, data=data, seconds=seconds)
    )
    book.save(out, seconds=seconds, params=params, flags=flags)
    print(tag, seconds, flags)
    if gate and flags:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--master", default="contour3")
    cli.add_argument("--source", default="skullcheck3")
    cli.add_argument("--calibration-tag", default="origin2")
    cli.add_argument("--level", type=int, choices=[0, 1, 2], default=1)
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
