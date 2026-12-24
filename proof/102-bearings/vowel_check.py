"""Evaluate the matched vowel edits on a common head frame. Offline only."""

from pathlib import Path
from time import monotonic
import argparse
import cv2
import numpy as np
from PIL import Image, ImageDraw
from ray_plot import label, INK, BG, MUTED, AMBER, MINT
from cache100 import verify, read, proof, write, valid
from correspond import BASE, checksum
from vowels102 import baseline, split, SUBJECTS, ANGLES, GOALS
from fixed_skull import anchors, points
from inspection.frame_evidence import Features, alignment
from inspection.incisal_edge import lower_boundary, difference
from inspection.records import Record, contract, signature
from vowel_action import action as role
from inspection.aperture_conflict import assess, classify
from inspection.visibility import infer
from inspection.sam import stamp
from mouth import GROUPS
from archive101 import Sample, CACHE, encoder
from calibrate101 import restore, load, classify as readout, PALETTE

KEYS = ("smile", "prior", "seen", "still", "info", "pair")
TITLES = (
    "Smile",
    "Original vowel",
    "Smile as source",
    "With jaw instruction",
    "Third reference",
    "Two-angle sheet",
)
SIZES = (600, 400)


def cases():
    for k in ANGLES:
        for action in GOALS:
            yield ("nessa", action, k)
    for actor in SUBJECTS[1:]:
        yield (actor, "aa", "turn")


def stimulus(case, method):
    actor, action, k = case
    original, smile = baseline(*case)
    if method == "smile":
        return smile
    if method == "prior":
        return original
    if method == "pair" and actor == "nessa":
        return split(action).label
    if method in ("seen", "still", "info"):
        return method + "_" + original
    raise ValueError(method)


def read_frame(case, method):
    k = stimulus(case, method)
    photo = proof(k)
    if method == "pair":
        w, h = photo.size
        ix = ANGLES.index(case[2])
        photo = photo.crop((ix * w // 2, 0, (ix + 1) * w // 2, h)).resize(
            (2048, 2560), Image.Resampling.LANCZOS
        )
        feat = Features.measure(np.asarray(photo))
    else:
        feat = points(k)
    return np.asarray(photo), feat, verify(k)["sha"]


def register(reference, new, band, site, scale):
    p, q = reference.mutual(new)
    x, y = p.astype(int).T
    keep = band[y, x]
    return alignment(p[keep], q[keep], site, cut=3 * scale, min_span=110 * scale)


def texture(smile, new, mask):
    # A relative signal. Never call increased high-frequency power pore detail.
    a, b = [cv2.cvtColor(pic, cv2.COLOR_RGB2GRAY).astype("f") for pic in (smile, new)]
    m = cv2.erode(mask.astype("B"), np.ones((25, 25), "B")) > 0
    m[int(0.3 * m.shape[0]) :] = False
    m &= (a > 45) & (a < 225) & (b > 45) & (b < 225)
    if m.sum() < 200:
        return None
    d = {}
    for width in (1.0, 3.0, 8.0):
        x, y = [
            (
                cv2.GaussianBlur(p, (0, 0), width * 0.5)
                - cv2.GaussianBlur(p, (0, 0), width * 1.5)
            )[m]
            for p in (a, b)
        ]
        d[str(width)] = dict(
            ratio=float(y.std() / max(x.std(), 0.01)),
            correlation=float(np.corrcoef(x, y)[0, 1]),
        )
    return d


def probe(sensor, model, sample):
    base = BASE / "vowel_readings"
    base.mkdir(exist_ok=True)
    identity = signature(
        [
            sample.name,
            sample.sha,
            stamp(sample.rgb),
            sensor.version,
            checksum(CACHE / "readout2/receipt.json"),
        ]
    )
    file = base / (identity + ".npz")
    if not file.exists():
        prob = readout(model, load(sensor, "vowels102", sample))
        with file.open("xb") as f:
            np.savez_compressed(f, prob=prob)
        write(file.with_suffix(".json"), dict(key=identity, sha=checksum(file)))
    rec = read(file.with_suffix(".json"))
    if rec != {"key": identity, "sha": checksum(file)}:
        raise ValueError("Check replay of oral readout")
    with np.load(file) as data:
        prob = data["prob"]
    n, x, stat, _ = cv2.connectedComponentsWithStats(
        (prob.mean(0).argmax(-1) > 0).astype("B")
    )
    if n < 2:
        raise ValueError("No visible mouth")
    support = cv2.dilate(np.uint8(x == 1 + stat[1:, 4].argmax()), np.ones((7, 7), "B"))
    support = cv2.resize(support, SIZES, interpolation=cv2.INTER_NEAREST) > 0
    g = {k: infer(prob, c, support.shape, support) for k, c in GROUPS.items()}
    mouth = PALETTE[prob.mean(0).argmax(-1)]
    heat = cv2.resize(mouth, SIZES, interpolation=cv2.INTER_NEAREST)
    return g, heat, rec


def audit_case(case, sensor, model, select):
    actor, action, k = case
    original, smile = baseline(*case)
    ref = "c" + k if actor == "nessa" else actor + "_anchor_turn"
    band, site = anchors(ref)
    fixed, raw, sha = read_frame(case, "smile")
    scale = fixed.shape[1] / 2048.0
    center = site + [0.0, 34.0 * scale]
    outer = np.array(SIZES) * scale
    origin = center - 0.5 * (outer - 1.0)
    crop = np.column_stack([np.eye(2) / scale, (0.5 - origin) / scale - 0.5])
    if (origin < 0).any() or np.any(origin + outer > np.asarray(fixed.shape[1::-1])):
        raise ValueError("Outside image")
    records = {}
    plates = {}
    for method in select:
        rgb, live, sha = read_frame(case, method)
        if fixed.shape != rgb.shape:
            raise ValueError("Registration dimensions")
        stat = register(raw, live, band, site, scale)
        log = records[method] = dict(sha=sha, source=stimulus(case, method), pose=stat)
        plates[method] = dict(full=rgb)
        if method != "smile":
            log["action"] = role(case, method, log["source"], rgb)
        if not stat["reliable"]:
            print("held", case, method, stat["reason"])
            continue
        M = np.array(stat["matrix"])
        full = cv2.warpAffine(rgb, M, rgb.shape[1::-1])
        log["texture"] = texture(fixed, full, band)
        transform = crop @ np.vstack([M, [0.0, 0.0, 1.0]])
        pic = cv2.warpAffine(rgb, transform, SIZES)
        # Patch centre is fixed for the entire sweep. No lip or tooth shifts.
        sample = Sample("v" + stamp(pic)[:32], pic, None, sha, actor, k, action)
        g, heat, rec = probe(sensor, model, sample)
        log["probe"] = rec
        log["crop"] = transform.tolist()
        log["area"] = {j: int(a.likely.sum()) for j, a in g.items()}
        log["reflection"] = {j: a.split_dice for j, a in g.items()}
        outside = (
            g["opening"].core
            & ~g["upper_teeth"].possible
            & ~g["lower_teeth"].possible
            & ~g["tongue"].possible
        )
        top = g["upper_teeth"]
        data = (pic, top.core, top.likely, outside)
        enamel = classify(*data)
        plate = plates[method]
        plate.update(pic=pic, heat=heat, g=g, data=data, rays=enamel)
        if method == "smile":
            continue
        first = plates["smile"]
        prior = first["rays"]
        tests = compare(prior, enamel)
        log["tests"] = tests
        log["robust"] = []
        for blur in [1.0, 1.5, 2.0]:
            for depth in [4, 5, 7]:
                trials = [
                    classify(*frame["data"], blur=blur, depth=depth)
                    for frame in [first, plate]
                ]
                log["robust"].append(dict(blur=blur, depth=depth, **compare(*trials)))
        print(
            "/".join(case),
            method,
            tests["margin"],
            tests["shared"],
            tests["injected"],
            tests["columns"],
            round(stat["held_radius_px"], 2),
            log["area"]["opening"],
            flush=True,
        )
    return records, plates


def compare(first, second):
    r = assess(first.solid, second.open)
    moved = np.zeros_like(first.solid)
    moved[25:] = first.solid[:-25]
    # A shift never gets credit just because the changed view hides the teeth.
    r.update(
        columns=int(second.eligible.sum()),
        injected=assess(moved, second.open)["margin"],
    )
    overlap = first.eligible & second.eligible
    delta = second.edge[overlap] - first.edge[overlap]
    r.update(
        common=int(overlap.sum()),
        edge=float(np.median(delta)) if len(delta) >= 8 else None,
    )
    return r


def line(frame, **kw):
    return lower_boundary(
        frame["pic"], frame["g"]["upper_teeth"], frame["g"]["opening"], **kw
    )


def shifts(records, plates):
    traces = {}
    for name, p in plates.items():
        if "pic" in p:
            p["edge"] = line(p)
            traces[name] = p["edge"]
    for name, t in traces.items():
        if name == "smile":
            continue
        r = records[name]
        r["offset"] = difference(traces["smile"], t)
        r["sensitivity"] = []
        if "prior" in traces:
            r["matched"] = difference(traces["smile"], t, traces["prior"])
            r["matched_prior"] = difference(traces["smile"], traces["prior"], t)
        for blur in (1.0, 1.35, 1.8):
            for expand in (7, 11, 15):
                first, second = (
                    line(plates[m], expand=expand, blur=blur) for m in ("smile", name)
                )
                r["sensitivity"].append(
                    dict(blur=blur, expand=expand, **difference(first, second))
                )


def draw_panel(out, title, records, plates):
    width = 360 * len(plates) + 16
    main = Image.new("RGB", (width, 663), BG)
    b = ImageDraw.Draw(main)
    label(b, (14, 9), title, 25, INK, True)
    label(
        b,
        (15, 46),
        "Same upper head registration throughout. The gold trace follows the fixed smile. Teal shows the visible tooth edge.",
        18,
        MUTED,
    )
    aux = Image.new("RGB", (width, 833), BG)
    a = ImageDraw.Draw(aux)
    label(a, (14, 10), title + "    /    Evidence and coverage", 24, INK, True)
    for i, (name, p) in enumerate(plates.items()):
        x = 10 + i * 360
        r = records[name]
        text = TITLES[KEYS.index(name)]
        label(b, (x + 5, 84), text, 20, INK, True)
        label(a, (x + 5, 55), text, 20, INK, True)
        aux.paste(
            Image.fromarray(p["full"]).resize((286, 358), Image.Resampling.LANCZOS),
            (x + 34, 94),
        )
        if name != "smile":
            action = r["action"]
            state = action["state"]
            label(
                a,
                (x + 6, 704),
                "Expression    /    " + state,
                18,
                AMBER if state == "excess" else INK,
                True,
            )
            if "bias" in action:
                for j, (part, u) in enumerate(action["bias"].items()):
                    score = "%+.2f" % u if u is not None else "weak"
                    label(
                        a,
                        (x + 6, 730 + 23 * j),
                        {
                            "corners": "Smile and width",
                            "lids": "Lid narrowing",
                            "malar": "Cheek rise",
                        }[part]
                        + "    "
                        + score,
                        17,
                        AMBER if part in action["carryover"] else MUTED,
                    )
        else:
            label(a, (x + 6, 705), "Retained smile", 18, INK, True)
            label(a, (x + 6, 735), "0 matches the front action.", 17, MUTED)
            label(a, (x + 6, 762), "+1 is one full smile above it.", 17, MUTED)
        if "pic" not in p:
            label(b, (x + 6, 200), "Registration held", 19, AMBER, True)
            label(b, (x + 6, 234), r["pose"].get("reason", "Unknown"), 18, MUTED)
            continue
        pic = p["pic"].copy()
        main.paste(
            Image.fromarray(pic).resize((355, 237), Image.Resampling.LANCZOS), (x, 122)
        )
        for edge, c in [(plates["smile"]["edge"], AMBER), (p["edge"], MINT)]:
            for j in np.flatnonzero(edge.valid):
                y = edge.y[j]
                pic[y - 1 : y + 2, j] = c
        main.paste(
            Image.fromarray(pic).resize((355, 237), Image.Resampling.LANCZOS), (x, 366)
        )
        aux.paste(
            Image.fromarray(p["heat"]).resize((355, 237), Image.Resampling.NEAREST),
            (x, 458),
        )
        if name == "smile":
            label(b, (x + 6, 610), "Edge reference", 18, INK, True)
            label(
                b,
                (x + 6, 634),
                str(int(p["edge"].valid.sum())) + " visible columns",
                16,
                MUTED,
            )
        else:
            d = r["offset"]
            label(
                b,
                (x + 6, 610),
                ("%+.1f px" % d["median"] if d["eligible"] else "Weak edge")
                + "   /   "
                + str(d["columns"])
                + " shared columns",
                18,
                INK,
                True,
            )
            z = r["tests"]
            heads = (
                "Cavity test lacks support"
                if z["injected"] < 4 or z["columns"] < 12
                else "Cavity overlap   %d px" % z["shared"]
            )
            label(b, (x + 6, 634), heads, 16, MUTED)
    main.save(out.with_suffix(".jpg"), quality=97, subsampling=0)
    aux.save(out.with_name(out.name + "_detail.jpg"), quality=96, subsampling=0)


def record(log, case, out, records):
    actor, action, k = case
    view = k if actor == "nessa" else actor
    name = "_".join((action, view))
    key = log.case(
        action,
        view,
        {m: r["sha"] for m, r in records.items()},
        plate=name + ".jpg",
        detail=name + "_detail.jpg",
    )
    for m, r in records.items():
        if m == "smile":
            continue
        p = r["pose"]
        act = r["action"]
        readings = [v for v in act.get("bias", {}).values() if v is not None]
        score = max(0.0, max(readings)) if readings else None
        log.add(
            key,
            m,
            "expression",
            act["state"],
            "smile",
            error=score,
            coverage=len(readings) / 3.0,
            tolerance=0.1,
            details=act,
        )
        t = r.get("tests")
        if t:
            d = r["offset"]
            samples = r["sensitivity"]
            margin = [v["median"] for v in samples if v["eligible"]]
            dependable = len(margin) == len(samples) and np.ptp(margin) <= 3.0
            state = "weak" if not dependable else "excess" if d["p90"] > 6 else "within"
            log.add(
                key,
                m,
                "edge",
                state,
                "px",
                error=d.get("p90"),
                tolerance=1.0,
                coverage=d["fraction"],
                details=dict(
                    reading=d,
                    repeat=margin,
                    same_support=r.get("matched"),
                    original=r.get("matched_prior"),
                ),
            )
            if r.get("texture"):
                x = r["texture"]["3.0"]
                log.add(
                    key,
                    m,
                    "detail",
                    (
                        "excess"
                        if x["ratio"] > 1.5
                        else "deficit" if x["ratio"] < 0.67 else "screened"
                    ),
                    "relative",
                    error=abs(float(np.log(max(0.001, x["ratio"])))),
                    tolerance=0.1,
                    details=r["texture"],
                )
            ok = t["injected"] >= 4 and t["columns"] >= 12
            status = "weak" if not ok else "excess" if t["margin"] >= 4 else "screened"
            log.add(
                key,
                m,
                "cavity",
                status,
                "px",
                error=t["margin"],
                tolerance=0.5,
                coverage=min(1.0, t["columns"] / 24),
                details=t,
            )
        else:
            for j in ("edge", "cavity"):
                log.add(key, m, j, "rejected", "px", coverage=0, reason=p["reason"])
        log.add(
            key,
            m,
            "registration",
            "within" if p["reliable"] else "weak",
            "px",
            error=p.get("held_radius_px"),
            tolerance=0.25,
            coverage=p.get("held_inliers", 0) / max(1, p.get("tested", 0)),
            details=p,
        )
    return name


def run(tag, arm="all", gate=False):
    begin = monotonic()
    out = CACHE / valid(tag)
    out.mkdir()
    sensor = encoder()
    model = restore(sensor, CACHE / "readout2")
    paths = [
        Path(__file__),
        Path(__file__).with_name("vowels102.py"),
        Path(__file__).with_name("vowel_action.py"),
    ]
    lib = BASE.parents[1] / "pipeline/inspection"
    rules = contract(
        paths
        + [
            lib / n
            for n in (
                "aperture_conflict.py",
                "expression_guard.py",
                "incisal_edge.py",
                "oral_probe.py",
                "frame_evidence.py",
                "visibility.py",
            )
        ]
    )
    src = checksum(CACHE / "readout2/receipt.json")
    log = Record("development", tag, src, "development", "vowel_edits", rules)
    book = {}
    for c in cases():
        select = KEYS if c[0] == "nessa" else KEYS[:-1]
        if arm == "source":
            select = select[:3]
        if arm == "triple":
            select = KEYS[:-1]
        if arm == "single":
            select = select[:4]
        records, plates = audit_case(c, sensor, model, select)
        shifts(records, plates)
        name = record(log, c, out, records)
        book[name] = records
        draw_panel(
            out / name,
            "   /   ".join(
                (
                    c[0].capitalize(),
                    c[1].upper(),
                    "From below" if c[2] == "low" else "Turn",
                )
            ),
            records,
            plates,
        )
    write(out / "edits.json", book)
    sec = round(monotonic() - begin, 3)
    log.save(out, results=checksum(out / "edits.json"), seconds=sec)
    print(tag, sec)
    if gate and any(
        d["status"] not in ("screened", "within") for d in log.rows.values()
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument(
        "--arm", choices=("source", "single", "triple", "all"), default="all"
    )
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
