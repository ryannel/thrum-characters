"""Trace image contacts with no jaw, arch, template IDs or facial expression rig."""

import argparse
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from archive101 import CACHE
from target import read, write, HOME
from cache100 import valid
from tooth_address import readings, fingerprint
from face_angles import observed, recorded
from profile_check import lenses, mouth_center
from harness.stage import invert, apply
from inspection.records import checksum
from inspection.tooth_junctions import ordered, track_name
from inspection.view_conflict import Constellation, summary
from plates import label, INK, MINT, BG, MUTED, AMBER

ACTS = ("smile", "bite")
ORDER = ("front", "low", "right45", "left", "right")


def observations(s, m, row, pair):
    if (
        s.source != row["sha"]
        or s.split != "fit"
        or pair["tests"]["neutral"]["live_sha"] != row["parent"]
    ):
        raise ValueError("Check capture")
    mark = None if s.marks is None else s.marks[13]
    group, numbers = ordered(m, s.plane.step, s.profile, mark)
    test = pair["tests"]["neutral"]
    action = None if s.action == "smile" else pair["tests"][s.action]
    if test["fixed_sha"] != (action["fixed_sha"] if action else row["sha"]) or (
        action and action["live_sha"] != row["sha"]
    ):
        raise ValueError("Check repeated angle")
    contacts = {}
    for code, item in group.items():
        xy = item["xy"]
        # Exact inverse of Plane.photo's crop and the stored registration.
        base = (
            xy - 0.5 * (np.asarray(s.plane.size) - 1)
        ) * s.plane.step / s.plane.pitch + s.plane.center
        raw = apply(invert(np.asarray(row["warp"])), base)
        head = None
        if test["reliable"] and (action is None or action["reliable"]):
            in_smile = apply(np.array(action["matrix"]), raw) if action else raw
            head = apply(invert(np.asarray(test["matrix"])), in_smile).tolist()
        contacts[track_name(code)] = dict(
            code=code,
            xy=xy.tolist(),
            span_native=(item["span"] * s.plane.step / s.plane.pitch).tolist(),
            samples=item["samples"],
            segs=list(item["segs"]),
            old=base.tolist(),
            raw=raw.tolist(),
            head=head,
            eligible=abs(code) <= 3 and item["samples"] >= 4,
        )
    return dict(
        bearing=s.bearing,
        action=s.action,
        stamp=fingerprint(m),
        source=s.source,
        profile=s.profile,
        ordinal={str(i): int(a) for i, a in numbers.items()},
        pitch=s.plane.pitch,
        contacts=contacts,
    )


def points(photos, key, act, views=ORDER):
    d = {}
    for k in views:
        if act + "_" + k not in photos:
            continue
        row = photos[act + "_" + k]["contacts"]
        u = {
            j: np.asarray(p[key])
            for j, p in row.items()
            if p["eligible"] and p[key] is not None
        }
        if u:
            d[k] = u
    # Keep singletons in the receipt. A free 3D solve cannot test them.
    return {
        k: {j: v for j, v in m.items() if sum(j in h for h in d.values()) > 1}
        for k, m in d.items()
    }


def transfers(c, p, photos, metric):
    common = sorted(
        set(points(photos, metric, "smile")) & set(points(photos, metric, "bite"))
    )
    tests = {
        act: Constellation(c, points(photos, metric, act, common), p) for act in ACTS
    }
    out = {}
    for key, test in tests.items():
        other = next(a for a in ACTS if a != key)
        pre = tests[other].coherent()
        if pre is None:
            out[key] = dict(reason="insufficient support")
            continue
        before = []
        after = []
        for j in test.ids:
            a, ok = test.position(j)
            b, valid = test.position(j, pre)
            if ok and valid:
                before.extend(test.bundle(j).residual(a))
                after.extend(test.bundle(j, pre).residual(b))
        out[key] = dict(
            views=common,
            train=other,
            fixed=summary(before),
            different_action=summary(after),
        )
    return out


def chart(root, act, photos, src, scores):
    # The thumbnail stays in the original registered crop. Orange lines
    # show the projection without offsets, each point free in three axes.
    frames = [act + "_" + k for k in ORDER if act + "_" + k in photos]
    board = Image.new("RGB", (1160, 71 + len(frames) * 214), BG)
    b = ImageDraw.Draw(board)
    label(b, (12, 10), "Upper teeth    /    " + act, 21, INK, True)
    label(b, (588, 10), "Fixed cameras    /    free 3D points", 21, INK, True)
    label(b, (12, 38), "Photo landmarks in green", 16, MINT)
    label(b, (588, 38), "Where the shared points land in orange", 16, AMBER)
    for i, case in enumerate(frames):
        s, g, m = src[case]
        rec = photos[case]
        y = int(np.median(np.where(g["opening"].likely)[0]))
        y = int(np.clip(y, 80, 300))
        for mode in range(2):
            cell = Image.fromarray(s.rgb).resize((1200, 800), Image.Resampling.LANCZOS)
            d = ImageDraw.Draw(cell)
            for j, entry in rec["contacts"].items():
                if j not in scores["points"]:
                    continue
                status = scores["points"][j]["views"].get(s.bearing, {})
                if "fixed" not in status:
                    continue
                v = 2.0 * np.asarray(entry["xy"])
                x, h = v.round().astype(int)
                if mode:
                    uv = (
                        (
                            v
                            + 2.0
                            * np.asarray(status["fixed"])
                            * s.plane.pitch
                            / s.plane.step
                        )
                        .round()
                        .astype(int)
                    )
                    a, c = uv
                    for width, color in [(6, BG), (3, AMBER)]:
                        d.line((x, h, a, c), fill=color, width=width)
                    d.ellipse(
                        (a - 6, c - 6, a + 6, c + 6), fill=AMBER, outline=BG, width=2
                    )
                else:
                    d.line((x, h, x, h + 27), fill=MINT, width=3)
                    d.rectangle((x - 18, h + 27, x + 17, h + 53), fill=BG)
                    label(d, (x - 13, h + 27), j, 18, MINT, True)
                d.ellipse((x - 5, h - 5, x + 5, h + 5), fill=MINT, outline=BG, width=2)
            cell = cell.crop((40, 2 * y - 158, 1160, 2 * y + 202))
            pos = 65 + i * 214
            board.paste(
                cell.resize((564, 181), Image.Resampling.LANCZOS),
                (12 + mode * 574, pos + 24),
            )
            if not mode:
                label(b, (12, pos), s.bearing, 16, MUTED)
    board.save(root / (act + ".jpg"), quality=97, subsampling=0)


def run(
    tag, capture="crowncache1", skull="skullcheck3", alternates=("precam2", "fixedcam1")
):
    tick = monotonic()
    path = CACHE / valid(skull) / "pairs.json"
    rec = read(path)
    cfg, _, src = readings(capture)
    records = cfg["records"]
    if (
        cfg["split"] != "fit"
        or rec["version"] != 2
        or rec["records"] != records
        or rec["cameras"] != checksum(HOME / records / "cameras.json")
    ):
        raise ValueError("Check provenance")
    base = recorded(records)[2]
    p = mouth_center(records)
    out = CACHE / valid(tag)
    out.mkdir()
    shots = {a: observed(records, a) for a in ACTS}
    photos = {
        case: observations(s, m, shots[s.action][s.bearing], rec["pairs"][s.bearing])
        for case, (s, _, m) in src.items()
        if s.action in ACTS
    }
    data = {}
    for tag in ["recorded", *alternates]:
        c = dict(base)
        if tag != "recorded":
            c.update(lenses(tag, records))
        result = {}
        for metric in ("old", "head"):
            temp = {}
            for act in ACTS:
                q = points(photos, metric, act)
                probe = Constellation(c, q, p)
                r = probe.test()
                print(
                    tag,
                    metric,
                    act,
                    {
                        k: round(x["rms"], 2) if x["n"] else None
                        for k, x in r["means"].items()
                    },
                    flush=True,
                )
                temp[act] = r
                if tag == "recorded" and metric == "old":
                    chart(out, act, photos, src, r)
            temp["transfer"] = transfers(c, p, photos, metric)
            result[metric] = temp
        data[tag] = dict(
            audits=result,
            camera=(
                rec["cameras"]
                if tag == "recorded"
                else checksum(CACHE / tag / "trial.json")
            ),
        )
    write(
        out / "network.json",
        dict(
            version=1,
            capture=capture,
            source=checksum(CACHE / capture / "capture.json"),
            skull=skull,
            registration=checksum(path),
            records=records,
            photos=photos,
            outcomes=data,
            seconds=round(monotonic() - tick, 2),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--skull", default="skullcheck3")
    cli.add_argument("--capture", default="crowncache1")
    cli.add_argument("--alternates", nargs="*", default=["precam2", "fixedcam1"])
    run(**vars(cli.parse_args()))
