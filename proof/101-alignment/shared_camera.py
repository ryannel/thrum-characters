"""One camera per bearing for a neutral head and the upper dental arch.

Read cached, registered observations. Never read or move the fitted mesh in
the bundle. Save assignments, all attempted projections and prediction tests.
"""

from pathlib import Path
import argparse
from time import monotonic
import cv2
import numpy as np
from PIL import Image, ImageDraw
from target import read, write, SUBJECT
from cache100 import verify, valid, proof
from archive101 import CACHE
from take100 import portrait_layout
from registered import registered
from targets100 import source
from source_geometry import ORDER, points
from inspection.plane import Plane
from inspection.records import checksum, contract, Record, signature
import inspection.arch_bundle
import inspection.silhouette_rays
from camera_sensitivity import TRAIN, CONTROL, OUTER, NOMINAL, regions, CameraTest
from plates import label, AMBER, MINT, INK, BG, MUTED
from camera_sensitivity import facial, rhs, lhs
from inspection.arch_bundle import HeadBundle, projected, archfit, summary
from inspection.silhouette_rays import contour, clearance
from inspection.projection import unit
from inspection.rank_guard import alternative

# exclude peripheral and brow landmarks from calibration, keep for checking.
CENTER = facial([6, 197, 195, 5, 4, 8, 9, 133, 173, 51, 45, 115, 97, 49, 122, 193])
PAIRS = (
    list(zip(map(str, rhs), map(str, lhs)))
    + [("eyeL", "eyeR")]
    + [(f"R{n}", f"L{n}") for n in (1, 2, 3)]
)


def prepare(ds, marks, eyes, keys, scale, *, broad=False):
    edges = {}
    distances = {}
    normals = {}
    face = regions(marks, TRAIN if broad else CENTER)
    for k in keys:
        d = ds[k]
        edges[k] = contour(d["fg"], d["sz"], marks[k][4, 1] + 30)
        data = {**face[k], **eyes[k]}
        v = (
            (np.array(list(data.values())) + 0.5) / d["sz"] * d["fg"].shape[::-1] - 0.5
        ).astype("f")

        def get(a):
            return cv2.remap(
                a.astype("f"), v[:, None, :], None, cv2.INTER_LINEAR
            ).reshape(len(v), -1)

        good = cv2.erode((d["ok"].all(0) & d["fg"]).astype("B"), np.ones((7, 7), "B"))
        select = get(good)[:, 0] > 0.97
        z = get(d["z"].mean(0))[:, 0]
        z = (z - np.median(z[select])) / (scale * d["pitch"])
        directions = unit(get(cv2.GaussianBlur(d["normal"].mean(0), (0, 0), 2.6)))
        distances[k] = {n: z[i] for i, n in enumerate(data) if select[i]}
        normals[k] = {n: directions[i] for i, n in enumerate(data) if select[i]}
    return dict(
        face=face,
        eyes=eyes,
        edges=edges,
        twins=PAIRS,
        ranges=distances,
        normals=normals,
    )


def evidence(network, pupils, fields, width=480):
    directory = CACHE / valid(network)
    e = directory / "network.json"
    eye = CACHE / valid(pupils) / "eye.json"
    norms = CACHE / valid(fields) / "profiles.json"
    meta = read(e)
    skull = CACHE / valid(meta["skull"]) / "pairs.json"
    d = read(skull)
    pupil = read(eye)
    checks = read(norms)
    if (
        checksum(skull) != meta["registration"]
        or pupil["source"] != checksum(skull)
        or checks["network"] != checksum(e)
    ):
        raise ValueError("Check upstream studies")
    eyes = {k: {} for k in ORDER}
    for key, v in pupil["observations"]["neutral"].items():
        k, side = key.split("_")
        if k not in eyes:
            continue
        if d["pairs"][k]["tests"]["neutral"]["live_sha"] != v["source"]:
            raise ValueError("Check pupil source")
        if v["status"] == "supported":
            eyes[k]["eye" + side] = np.array(v["registered"])
    ds = {}
    teeth = points(meta["photos"], "head", "smile")
    bite = points(meta["photos"], "head", "bite")
    validation = {k: bite.get(k, {}) for k in ORDER}
    stable = {}
    for k in ORDER:
        test = d["pairs"][k]["tests"]["neutral"]
        key = test["live"]
        row = verify(key)
        if row["sha"] != test["live_sha"] or not test["reliable"]:
            raise ValueError("Check upper alignment")
        for a, samples in [("smile", teeth), ("bite", validation)]:
            if not samples[k]:
                continue
            ref = meta["photos"][a + "_" + k]
            reg = d["pairs"][k]["tests"]["neutral" if a == "smile" else "bite"]
            photo = reg["fixed" if a == "smile" else "live"]
            support = checks["cases"][a + "_" + k]
            if (
                verify(photo)["sha"] != ref["source"]
                or support["source"] != ref["source"]
            ):
                raise ValueError("Check registered mouth source")
            if a == "smile":
                stable[k] = {
                    j: support["rows"][j]["source"]["turn"]["status"]
                    for j in samples[k]
                }
        size = np.asarray(row["size"])
        fg = portrait_layout(key, width=width)["foreground"]
        _, mk, _ = source(key)
        pitch = meta["photos"]["smile_" + k]["pitch"]
        plane = Plane((size - 1) * 0.5, pitch, fg.shape[::-1], pitch * size[0] / width)
        pair, rgb = registered(plane, key, np.eye(2, 3))
        ds[k] = dict(
            sz=size,
            fg=fg,
            rgb=rgb,
            mk=mk,
            pitch=pitch,
            z=np.array([o.z for o in pair]),
            normal=np.array([o.normal for o in pair]),
            ok=np.array([o.valid for o in pair]),
        )
    return dict(
        data=ds,
        eyes=eyes,
        smile=teeth,
        bite=validation,
        stable=stable,
        registration=d["pairs"],
        receipts={p.name: checksum(p) for p in (e, eye, norms, skull)},
    )


def head(book, focal, profile, broad=False):
    data = book["data"]
    sizes = {k: d["sz"] for k, d in data.items()}
    xy = {k: d["mk"] for k, d in data.items()}
    origin = {k: v[168] for k, v in xy.items()}
    scale = np.linalg.norm(xy["front"][468] - xy["front"][473]) / 63.0
    nominal = {**NOMINAL, "left": (-profile, -3.0, 0.0), "right": (profile, -3.0, 0.0)}
    model = CameraTest(sizes, nominal, origin, scale, focal)
    return HeadBundle(
        model, **prepare(data, xy, book["eyes"], ORDER, scale, broad=broad)
    )


def all_errors(parts):
    return summary(
        v for part in parts for row in part["errors"].values() for v in row.values()
    )


def body_checks(h, book, cameras, points, receipt):
    xy = {k: v["mk"] for k, v in book["data"].items()}
    report = {}
    for label, subset in [
        ("outer", OUTER),
        ("excluded", CONTROL),
        ("lateral", sorted(set(TRAIN) - set(CENTER))),
    ]:
        report[label] = h.scene.score(regions(xy, subset), cameras)
    report["transfer"] = projected(cameras, points, book["bite"])
    report["tangent"] = summary([r["error"]] for r in receipt["sides"] if r["fitted"])
    return report


def retained(h, book, cameras):
    result = {}
    for k in ORDER:
        prev = {i: row for i, row in book["smile"].items() if i != k}
        check = {k: book["smile"][k]}
        c, p, entry = h.fit(prev)
        predicted = projected(c, p, check)

        def spread(entry):
            d = np.array(list(entry["errors"][k].values()))
            return dict(
                mean=d.mean(0).tolist(),
                scatter=float(np.sqrt(np.mean(np.sum((d - d.mean(0)) ** 2, axis=1)))),
            )

        # Counterfactual attribution. This calibration saw the withheld sites.
        # It is kept separate from predictive errors.
        leaked = archfit(cameras, prev)
        fixed = projected(cameras, leaked, check)
        result[k] = dict(
            prediction=predicted, fixed=fixed, skull_shift=spread(predicted), fit=entry
        )
        print(
            k,
            round(predicted["total"]["rms"], 2),
            round(fixed["total"]["rms"], 2),
            flush=True,
        )
    return result


def predict_bite(book, h, held):
    """No measurements of the withheld smile enter a fold, including camera calibration."""
    results = {}
    for k in ORDER:
        if not book["bite"][k]:
            continue
        row = held[k]["fit"]
        xyz = {j: np.asarray(p) for j, p in row["tracks"].items()}
        target = {k: book["smile"][k]}
        comparison = {}
        for name, extra in [("neutral", None), ("with_bite", book["bite"][k])]:
            c, meta = h.one_lens(row, k, extra)
            comparison[name] = dict(meta, smile=projected(c, xyz, target))
        inputs = {
            j: (book["bite"][j] if j == k else x) for j, x in book["smile"].items()
        }
        c, p, t = h.fit(inputs)
        comparison["combined"] = dict(fit=t, smile=projected(c, p, target))
        print(
            "Bite bridge",
            k,
            [round(q["smile"]["total"]["rms"], 2) for q in comparison.values()],
            flush=True,
        )
        results[k] = comparison
    return results


def skip_marks(h, book):
    """Omit one contact at a time from the global solve, then predict it.

    The scalar distance along the curve is determined on the remaining
    bearings only. Native observations from the omitted site do not select
    any camera or either polynomial coefficient.
    """
    from scipy.optimize import minimize_scalar
    from inspection.arch_bundle import curve, side_index

    rows = {}
    all_sites = book["smile"]
    ids = sorted({j for m in all_sites.values() for j in m}, key=side_index)
    for i, site in enumerate(ids):
        inputs = {
            k: {j: v for j, v in q.items() if j != site} for k, q in all_sites.items()
        }
        c, p, t = h.fit(inputs)
        if not (t["ordered"] and t["concave"]):
            raise ValueError("Unordered held arch")
        coeff = np.asarray(t["curve"])
        left = p[ids[i - 1]][0] if i > 0 else p[ids[1]][0] - 16.0
        right = p[ids[i + 1]][0] if i + 1 < len(ids) else p[ids[-2]][0] + 16.0
        terms = {}
        source = {k: q[site] for k, q in all_sites.items() if site in q}
        for omit in source:

            def at(x):
                return curve(np.array([x]), coeff)[0]

            def fun(x):
                u = at(x)
                return sum(
                    np.sum((c[k].project(u)[:2] - xy) ** 2)
                    for k, xy in source.items()
                    if k != omit
                )

            result = minimize_scalar(fun, bounds=(left, right), method="bounded")
            if not result.success:
                raise ValueError("Check held site")
            value = c[omit].project(at(result.x))[:2] - source[omit]
            terms[omit] = dict(
                error=value.tolist(),
                xyz=at(result.x).tolist(),
                boundary=bool(min(result.x - left, right - result.x) < 0.001),
            )
        rows[site] = dict(terms=terms, fit=t)
    return rows


def compare_names(book, h):
    """Try a one-place ambiguity without dropping a single observation."""
    tests = {}
    for k in ("left", "right"):
        old = book["smile"][k]
        alt = {alternative(j, k): v for j, v in old.items()}
        if len(alt) != len(old):
            raise ValueError("Lost measurement")
        _, _, t = h.fit(book["smile"] | {k: alt})
        tests[k] = t
    return tests


def variants(book, h):
    tests = {}
    for k, args in [
        ("points", dict(model="free")),
        ("shape", dict()),
        ("central_less_eye", dict(eye=2.0)),
        ("without_fields", dict(depth=0.0, normal=0.0)),
        ("without_tangents", dict(outline=0.0)),
        ("supported_only", dict()),
    ]:
        teeth = book["smile"]
        if k == "supported_only":
            teeth = {
                v: {j: x for j, x in row.items() if book["stable"][v][j] == "localized"}
                for v, row in teeth.items()
            }
        c, p, t = h.fit(teeth, **args)
        tests[k] = dict(
            t, full=projected(c, p, book["smile"]), checks=body_checks(h, book, c, p, t)
        )
    c, p, t = h.fit()
    arch = archfit(c, book["smile"])
    tests["head_only"] = dict(
        t,
        full=projected(c, arch, book["smile"]),
        checks=body_checks(h, book, c, arch, t),
    )
    c, p, t = h.fit(book["bite"])
    tests["bite_only"] = dict(
        t, full=projected(c, p, book["smile"]), checks=body_checks(h, book, c, p, t)
    )
    return tests


def projection_plot(out, book, fit, held, views=ORDER, name="smile", bridge=None):
    if bridge:
        heads = ("Neutral head only", "Bite helps camera", "Bite helps camera and arch")
        views = tuple(k for k in views if k in bridge)
    else:
        heads = ("All five views fitted", "Teeth omitted at this angle")
    w, h = 439, 177
    board = Image.new(
        "RGB", (len(heads) * (w + 12) + 18, 92 + len(views) * (h + 36)), BG
    )
    b = ImageDraw.Draw(board)
    label(
        b,
        (14, 9),
        "Predicting the smile" if bridge else "One upper arch    /    Smile",
        22,
        INK,
        True,
    )
    label(b, (414, 13), "Measured", 16, MINT, True)
    label(b, (535, 13), "Projected", 16, AMBER, True)
    label(b, (658, 13), "Error in source pixels", 15, MUTED)
    for i, heading in enumerate(heads):
        label(b, (14 + i * (w + 12), 49), heading, 19, INK, True)
    for row, k in enumerate(views):
        r = book["registration"][k]["tests"]["neutral"]
        m = np.array(r["matrix"])
        orig = np.array(proof(r["fixed"]))
        xy = book["smile"][k]
        centre = np.mean(list(xy.values()), axis=0)
        # One native pixel per pixel before display. The reference stays fixed.
        origin = np.round(centre - [(w - 1) * 0.5, (h - 1) * 0.61])
        mat = cv2.invertAffineTransform(m)
        mat[:, 2] -= origin
        rgb = cv2.warpAffine(orig, mat, (w, h), flags=cv2.INTER_LANCZOS4)
        cases = (
            [bridge[k][tag]["smile"] for tag in ("neutral", "with_bite", "combined")]
            if bridge
            else [fit["teeth"], held[k]["prediction"]]
        )
        for i, case in enumerate(cases):
            x = 14 + i * (w + 12)
            y = 83 + row * (h + 36)
            err = case["errors"][k]
            rms = case["by_view"][k]["rms"]
            desc = {
                "low": "Low",
                "front": "Front",
                "right45": "Oblique",
                "left": "Left profile",
                "right": "Right profile",
            }[k]
            label(
                b,
                (x, y),
                desc + "    /    " + f"{rms:.1f} px RMS",
                16,
                MUTED if rms <= 6 else AMBER,
            )
            tile = Image.fromarray(rgb)
            pen = ImageDraw.Draw(tile)
            for key, delta in err.items():
                a, c = xy[key] - origin
                z, t = xy[key] - origin + delta
                pen.line((a, c, z, t), fill=BG, width=4)
                pen.line((a, c, z, t), fill=AMBER, width=2)
                pen.ellipse((z - 5, t - 5, z + 5, t + 5), outline=BG, width=4)
                pen.ellipse((z - 4, t - 4, z + 4, t + 4), outline=AMBER, width=2)
                pen.ellipse(
                    (a - 3, c - 3, a + 3, c + 3), outline=BG, fill=MINT, width=1
                )
            board.paste(tile, (x, y + 25))
    board.save(out / (name + ".jpg"), quality=97, subsampling=0)


def silhouette(book, h, cam):
    edge = {
        k: contour(v["fg"], v["sz"], v["mk"][4, 1] + 30)
        for k, v in book["data"].items()
    }
    distance = clearance(
        cam, {k: d["fg"] for k, d in book["data"].items()}, edge, h.front.pivot
    )
    result = {}
    for k, v in distance.items():
        bad = np.maximum(0, -v[:, 0])
        result[k] = dict(
            error=summary(bad[:, None]),
            bounds=int(v[:, 2].sum()),
            above_2=int((bad > 2).sum()),
            witness=edge[k][np.argmax(bad)].tolist(),
        )
    return result


def display(out, book, entry):
    """Show held facial detections even when the dental fit improves."""
    w = 354
    hh = 426
    tile = Image.new("RGB", (3 * w + 52, 103 + hh * 2), BG)
    b = ImageDraw.Draw(tile)
    label(b, (12, 10), "Neutral head    /    The same five cameras", 22, INK, True)
    label(b, (12, 44), "Photographed pupil", 16, MINT, True)
    label(b, (241, 44), "Central landmarks", 16, AMBER, True)
    red = (253, 126, 126)
    label(b, (472, 44), "Brow and outer lid, checked separately", 16, red, True)
    label(b, (819, 44), "dot    →    projection", 16, MUTED)
    for i, k in enumerate(ORDER):
        x, y = 12 + (w + 12) * (i % 3), 84 + hh * (i // 3)
        v = book["data"][k]
        origin = np.array([0.0, 0.0])
        fac = w / v["sz"][0]
        im = (
            Image.fromarray(v["rgb"])
            .resize((w, round(v["sz"][1] * fac)), Image.Resampling.LANCZOS)
            .crop((0, 0, w, hh - 42))
        )
        pen = ImageDraw.Draw(im)
        for group, col in [
            (entry["lateral"], red),
            (entry["face"], AMBER),
            (entry["eyes"], MINT),
        ]:
            for j, diff in group["errors"][k].items():
                a = book["eyes"][k][j] if j.startswith("eye") else v["mk"][int(j)]
                p = (a - origin) * fac
                q = p + np.asarray(diff) * fac
                if col == AMBER and str(j) not in (
                    "6",
                    "4",
                    "197",
                    "133",
                    "362",
                    "115",
                    "344",
                    "9",
                    "122",
                    "351",
                ):
                    continue
                for c, width in ((BG, 3), (col, 1)):
                    pen.line((*p, *q), fill=c, width=width)
                pen.ellipse((*list(p - 2.5), *list(p + 2.5)), fill=col, outline=BG)
                pen.ellipse((*list(q - 3.5), *list(q + 3.5)), outline=col, width=1)
        tile.paste(im, (x, y + 27))
        label(b, (x, y), k + "   /   " + f'{entry["angles"][i][0]:.1f}°', 16, INK)
    x = 2 * (w + 12) + 22
    y = hh + 112
    label(b, (x, y), "RMS in original pixels", 20, INK, True)
    for idx, (key, cap) in enumerate(
        [
            ("eyes", "Pupils"),
            ("face", "Central landmarks"),
            ("lateral", "Brow and outer lids"),
            ("teeth", "Tooth gaps"),
        ]
    ):
        label(b, (x, y + 53 + idx * 46), cap, 17, MUTED)
        label(
            b,
            (x + 254, y + 53 + idx * 46),
            f"{entry[key]['total']['rms']:.1f}",
            17,
            INK,
            True,
        )
    label(b, (x, y + 266), "The profile errors extend beyond", 16, INK)
    label(b, (x, y + 289), "the teeth. The detector infers", 16, INK)
    label(b, (x, y + 312), "brow positions on a hairless face.", 16, INK)
    tile.save(out / "head.jpg", quality=97, subsampling=0)


def viewer(out, book, summary_book, stage):
    source = signature(book["receipts"])
    rules = contract(
        [
            Path(__file__),
            Path(inspection.arch_bundle.__file__),
            Path(inspection.silhouette_rays.__file__),
        ]
    )
    log = Record(SUBJECT.title.lower(), valid(stage), source, "fit", "arch", rules)
    for k in ORDER:
        c = log.case("smile", k, [source, k], plate="smile.jpg", detail="head.jpg")

        def collect(event, zone, result):
            metric = result["by_view"][k]
            if set(result["errors"][k]) != set(book["smile"][k]):
                raise ValueError("Missing or different contacts")
            log.add(
                event,
                zone,
                "rms",
                "failed" if metric["rms"] > 6 else "check",
                "px",
                error=metric["rms"],
                tolerance=0.25,
                details=metric,
                diagnostic=6.0,
            )
            for site, err in result["errors"][k].items():
                log.add(
                    event,
                    zone,
                    site,
                    "check",
                    "px",
                    error=float(np.linalg.norm(err)),
                    tolerance=0.25,
                    delta=err,
                    support=book["stable"][k][site],
                )

        t = summary_book["fit"]
        held = summary_book["held"][k]
        collect(c, "joint", t["teeth"])
        collect(c, "predicted", held["prediction"])
        collect(c, "lens_saw_view", held["fixed"])
        for layer in ["face", "eyes", "lateral"]:
            log.add(
                c,
                "head",
                layer,
                "check",
                "px",
                error=t[layer]["by_view"][k]["rms"],
                tolerance=0.25,
            )
        for site, z in summary_book["omitted"].items():
            if k not in z["terms"]:
                continue
            v = z["terms"][k]
            log.add(
                c,
                "omit_contact",
                site,
                "check",
                "px",
                error=float(np.linalg.norm(v["error"])),
                tolerance=0.25,
                details=v,
            )
        for site, z in summary_book["hull"].items():
            if k == site:
                log.add(
                    c,
                    "head",
                    "outside",
                    "check",
                    "mm",
                    error=z["error"]["rms"],
                    tolerance=0.1,
                    details=z,
                )
        if k not in summary_book["transfer"]:
            continue
        test = log.case(
            "predict", k, [source, k, "bite"], plate="bridge.jpg", detail="head.jpg"
        )
        for zone, z in summary_book["transfer"][k].items():
            collect(test, zone, z["smile"])
    log.save(out, receipt=checksum(out / "shared.json"))


def run(
    tag,
    network="sourcegeo1",
    pupils="eyetrial2",
    fields="fieldcheck2",
    focal=6500.0,
    profile=80.0,
):
    tick = monotonic()
    out = CACHE / valid(tag)
    out.mkdir()
    book = evidence(network, pupils, fields)
    h = head(book, focal, profile)
    c, p, t = h.fit(book["smile"])
    if not (t["ordered"] and t["concave"]):
        raise ValueError("Check fitted curve")
    check = body_checks(h, book, c, p, t)
    lateral = regions(
        {k: d["mk"] for k, d in book["data"].items()}, sorted(set(TRAIN) - set(CENTER))
    )
    code, mask, obs = h.scene.geometry(lateral)
    free = h.scene.initial(obs, mask, c)
    t["lateral"] = projected(c, dict(zip(code, free)), lateral)
    display(out, book, t)
    print("All", t["teeth"]["total"], "eyes", t["eyes"]["total"], flush=True)
    pack = dict(
        version=2,
        inputs=dict(network=network, pupils=pupils, fields=fields),
        receipts=book["receipts"],
        focal=focal,
        profile=profile,
        fit=t,
        checks=check,
        stable=book["stable"],
        hull=silhouette(book, h, c),
    )
    held = retained(h, book, c)
    pack["held"] = held
    projection_plot(out, book, t, held)
    transfer = predict_bite(book, h, held)
    pack["transfer"] = transfer
    projection_plot(
        out,
        book,
        t,
        held,
        views=("left", "front", "low", "right45"),
        name="bridge",
        bridge=transfer,
    )
    omitted = skip_marks(h, book)
    pack["omitted"] = omitted
    pack["pooled"] = dict(
        held=all_errors(v["prediction"] for v in held.values()),
        fixed=all_errors(v["fixed"] for v in held.values()),
        withheld_point=summary(
            v["error"] for x in omitted.values() for v in x["terms"].values()
        ),
        comparable=all_errors(held[k]["prediction"] for k in transfer),
        **{
            method: all_errors(q[method]["smile"] for q in transfer.values())
            for method in ("neutral", "with_bite", "combined")
        },
    )
    print(
        "Withheld",
        {k: round(v["rms"], 2) for k, v in pack["pooled"].items()},
        flush=True,
    )
    pack["alternate"] = compare_names(book, h)
    pack["variants"] = variants(book, h)
    trials = {}
    for label, f, y, broad in [
        ("long", 14000.0, profile, False),
        ("short", 4400.0, profile, False),
        ("broad", focal, profile, True),
        ("nearprofile", focal, 90.0, False),
    ]:
        scene = head(book, f, y, broad)
        ca, pt, tr = scene.fit(book["smile"])
        trials[label] = dict(
            focal=f, profile=y, broad=broad, fit=tr, hull=silhouette(book, scene, ca)
        )
        print(
            label, tr["teeth"]["total"]["rms"], tr["eyes"]["total"]["rms"], flush=True
        )
    pack["trials"] = trials
    pack["seconds"] = round(monotonic() - tick, 2)
    write(out / "shared.json", pack)
    viewer(out, book, pack, tag)
    print(tag, pack["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--network", default="sourcegeo1")
    cli.add_argument("--pupils", default="eyetrial2")
    cli.add_argument("--fields", default="fieldcheck2")
    cli.add_argument("--focal", type=float, default=6500.0)
    cli.add_argument("--profile", type=float, default=80.0)
    run(**vars(cli.parse_args()))
