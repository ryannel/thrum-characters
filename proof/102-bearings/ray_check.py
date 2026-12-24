"""Audit collinearity of repeated rays before fitting any expression geometry."""

import argparse
from time import monotonic
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from ray_tracks import Sequence, STATES, CONTROL, EDGES, paired, samples, REF
from ray_plot import label, BG, MUTED, INK, AMBER, MINT, VIEWS, witness
from inspection.ray_motion import strip
from inspection.records import Record, contract, signature, checksum
from cache100 import valid, write, ROOT
from target import SUBJECT

CACHE = ROOT / ".cache/review101"
LIMIT = 2.0
MIN_N = 12


def describe(v):
    if not len(v):
        return None
    return dict(
        n=len(v),
        median=float(np.median(v)),
        p90=float(np.quantile(v, 0.9)),
        worst=float(np.max(v)),
    )


def counts(pairs, regions):
    result = {}
    for tag, q in pairs.items():
        data = strip(q)
        d = {}
        for zone, m in regions.items():
            items = {}
            for minimum in [3, 4, 5]:
                ids = m & (data.count >= minimum) & np.isfinite(q[:, 1, 0])
                items[str(minimum)] = describe(data.radius[ids])
            d[zone] = dict(eligible=int(m.sum()), by_count=items)
        result[tag] = d
    return result


def compare(x, y, p, reg, state):
    x, y = x.copy(), y.copy()
    if state == "active":
        x[:, 0] = np.nan
        y[:, 0] = np.nan
    common, truth = paired(x, y)
    simulated = truth.copy()
    # Move the observed smile in one camera only. No matcher or segmentation rerun.
    simulated[:, 1, 1] += 25.0
    result = counts(
        dict(photos=x, rig=y, matched=common, control=truth, shift=simulated), reg
    )
    X, Y = strip(common), strip(truth)
    valid = reg["mouth"] & (X.count >= 4) & np.isfinite(common[:, 1, 0])
    ids = np.flatnonzero(valid)
    selected = None
    if len(ids) >= MIN_N:
        j = ids[np.argsort(X.radius[ids], kind="stable")[len(ids) // 2]]
        med = [np.median(test.radius[ids]) for test in [X, Y]]
        selected = (p[j], common[j], truth[j], len(ids), med)
    return result, selected


def table(row, a, b, state):
    im = Image.new("RGB", (1110, 481), BG)
    d = ImageDraw.Draw(im)
    label(
        d,
        (20, 12),
        VIEWS[a]
        + " to "
        + VIEWS[b].lower()
        + "    /    "
        + ("Expressions only" if state == "active" else "Rest allowed"),
        24,
        INK,
        True,
    )
    label(
        d,
        (20, 54),
        "Smallest worst-case miss to any straight line, across four or more states including the smile",
        19,
        MUTED,
    )
    for x, s in [
        (20, "Measurements"),
        (380, "Mouth area"),
        (622, "Upper head"),
        (864, "Other"),
    ]:
        label(d, (x, 101), s, 19, INK, True)
    for i, (tag, title) in enumerate(
        [
            ("photos", "Reference images"),
            ("rig", "Known 3D rig"),
            ("matched", "References on shared pixels"),
            ("control", "Rig on shared pixels"),
            ("shift", "Injected 25 px on the rig"),
        ]
    ):
        y = 146 + i * 48
        if i == 2:
            d.line((20, y - 12, 1090, y - 12), fill=MUTED, width=1)
        label(d, (20, y), title, 18, INK, i in (2, 3))
        for x, zone in zip((380, 622, 864), ("mouth", "head", "other")):
            item = row[tag][zone]["by_count"]["4"]
            text = (
                "No matches"
                if item is None
                else "%.2f px    (%d)" % (item["median"], item["n"])
            )
            color = (
                MUTED
                if not item or item["n"] < MIN_N
                else AMBER if item["median"] > LIMIT else MINT
            )
            label(d, (x, y), text, 20, color, True)
    label(
        d,
        (20, 405),
        "Median in the second view. Counts are spatial samples. Grey means fewer than 12 samples.",
        17,
        MUTED,
    )
    label(
        d,
        (20, 440),
        "Shared pixels use exactly the same states in both tests. Alignment and matching errors are included.",
        17,
        MUTED,
    )
    return im


def write_case(log, out, photos, rig, a, b, p, reg, x, y, state):
    row, selected = compare(x, y, p, reg, state)
    stem = "_".join((state, a, b))
    name = stem + ".jpg"
    table(row, a, b, state).save(out / name, quality=96, subsampling=0)
    files = dict(plate=name)
    if selected:
        picture = witness(
            photos, a, b, *selected, "Smile and at least three other states."
        )
        files = dict(plate=stem + "_example.jpg", detail=name)
        picture.save(out / files["plate"], quality=97, subsampling=0)
    key = log.case(
        state,
        a + "_" + b,
        dict(ref=checksum(REF), data=photos.inputs(a, b), rig=rig.inputs(a, b)),
        **files
    )
    for tag, d in row.items():
        for zone, scores in d.items():
            u = scores["by_count"]["4"]
            n = 0 if not u else u["n"]
            if n < MIN_N:
                status = "insufficient"
            elif tag == "shift":
                status = "detected" if u["median"] > LIMIT else "failed"
            else:
                status = "within" if u["median"] <= LIMIT else "excess"
            log.add(
                key,
                zone,
                "line_" + tag,
                status,
                "px",
                error=(
                    (max(0.0, LIMIT - u["median"]) if tag == "shift" else u["median"])
                    if u
                    else None
                ),
                tolerance=0.25,
                coverage=n / max(1, scores["eligible"]),
                limit=LIMIT,
                details=scores,
            )
    print(
        key,
        [
            (tag, v and (v["n"], round(v["median"], 3)))
            for tag in ("matched", "control", "shift")
            for v in [row[tag]["mouth"]["by_count"]["4"]]
        ],
    )
    return row


def run(
    label, base="field1", mirror="flip1", step=14, tolerance=6.0, only=False, gate=False
):
    begin = monotonic()
    out = CACHE / valid(label)
    out.mkdir()
    if not 4 <= step <= 60 or not 1 <= tolerance <= 20:
        raise ValueError("Check sampling")
    photos = Sequence(STATES, base, mirror)
    rig = Sequence(CONTROL, base, mirror, known=True)
    spec = dict(
        code=contract(
            [
                Path(__file__),
                Path(__file__).with_name("ray_tracks.py"),
                Path(__file__).with_name("paths102.py"),
                ROOT / "pipeline/inspection/ray_motion.py",
                ROOT / "pipeline/inspection/dense_match.py",
            ]
        ),
        grid=step,
        require=MIN_N,
        maximum=LIMIT,
    )
    log = Record(
        SUBJECT.stem.lower(),
        label,
        checksum(REF),
        "development",
        "cross_view",
        signature(spec),
    )
    rows = {}
    for edge in EDGES:
        for a, b in (edge, edge[::-1]):
            p, reg, _ = samples(a, step)
            x, y = [d.follow(p, a, b, tol=tolerance, only=only) for d in (photos, rig)]
            stem = a + "_" + b
            with (out / (stem + ".npz")).open("xb") as f:
                np.savez_compressed(f, p=p, photos=x, rig=y, **reg)
            for state in ("active", "mixed"):
                rows[state + "_" + stem] = write_case(
                    log, out, photos, rig, a, b, p, reg, x, y, state
                )
    write(
        out / "audit.json",
        dict(
            stats=rows,
            photos=photos.receipts(),
            controls=rig.receipts(),
            samples={f.name: checksum(f) for f in out.glob("*.npz")},
        ),
    )
    log.save(
        out,
        elapsed=round(monotonic() - begin, 3),
        settings=spec,
        mirror_gate=tolerance,
        unaveraged=only,
        receipt=checksum(out / "audit.json"),
    )
    print(label, round(monotonic() - begin, 2))
    if gate and any(
        row["status"] not in ("within", "detected") for row in log.rows.values()
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--base", default="field1")
    parser.add_argument("--mirror", default="flip1")
    parser.add_argument("--step", type=int, default=14)
    parser.add_argument("--tolerance", type=float, default=6.0)
    parser.add_argument("--only", action="store_true")
    parser.add_argument("--gate", action="store_true")
    run(**vars(parser.parse_args()))
