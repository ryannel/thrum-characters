"""Neutral contour and motion, with the original upper head as the only registration."""

import argparse
from pathlib import Path
from time import monotonic
from PIL import Image, ImageDraw
import numpy as np
from target import read, write, HOME
from cache100 import valid
from archive101 import CACHE
from face_angles import observed
from targets100 import source
from pupil_check import plate
from harness.stage import Lens
from inspection.plane import Plane
from inspection import outline_motion as om, profile_span as ps
from inspection.records import Record, contract, checksum, signature
from inspection.projection import draw
from raster import raster
from registered import performance
from plates import label, clay, MINT, AMBER, INK, BG, MUTED


def inputs(record, skull, k, act):
    side = 1 if k == "right" else -1
    pitch = float(record["pitch"])
    if record["ref"] != skull["pairs"][k]["tests"]["neutral"]["live"]:
        raise ValueError("Check neutral frame")
    _, marks, _ = source(record["ref"])
    guess = marks[4]
    plane = Plane(
        guess + np.array([-side * 44.0, 34.0]) / pitch, pitch, (818, 758), 0.16
    )
    seed = plane.uv(guess)[1]
    obs = []
    receipts = []
    for a in ("neutral", act):
        x = plate(skull, k, a)
        if not x:
            return None
        rgb, warp, sha = x
        receipts.append(dict(photo=sha, warp=warp.tolist()))
        obs.append(plane.photo(rgb, warp))
    return dict(plane=plane, seed=seed, side=side, images=obs, receipts=receipts)


def calibration(tag):
    a = read(CACHE / valid(tag) / "placement.json")
    return a, {
        name: {
            k: Lens(
                **{
                    attr: (
                        np.asarray(p)
                        if attr in ("R", "center", "origin", "size")
                        else p
                    )
                    for attr, p in v.items()
                }
            )
            for k, v in row["lenses"].items()
        }
        for name, row in a["calibration"].items()
    }


def evidence(setting, skull_tag, shared):
    info, cal = calibration(setting)
    path = CACHE / valid(shared) / "shared.json"
    arc = read(path)
    net = read(CACHE / valid(arc["inputs"]["network"]) / "network.json")
    if checksum(path) != info["shared"] or net["skull"] != skull_tag:
        raise ValueError("Check input registration")
    skull = read(CACHE / valid(skull_tag) / "pairs.json")
    if (
        skull["records"] != net["records"]
        or read(CACHE / valid(net["capture"]) / "capture.json")["split"] != "fit"
    ):
        raise ValueError("Check split")
    records = observed(net["records"], "smile")
    return info, cal, records, skull


def readings(inputs, pose, steps, cal, k, show=("recorded",)):
    side = inputs["side"]
    step = inputs["plane"].step
    plane = inputs["plane"]
    rest, action = inputs["images"]
    before, after = [ps.boundary(z, side) for z in [rest, action]]
    curves = dict(photo=(before, after))
    tiles = dict(photo=[Image.fromarray(z) for z in [rest, action]])
    ref = om.measure(before, after, step, inputs["seed"])
    entries = dict(photo=ref)
    for name, lenses in cal.items():
        lens = lenses[k]
        pics = []
        edge = []
        for i, v in enumerate(steps):
            if name in show:
                screen = draw(lens, plane, v, pose.tri, pose.part)
                pics.append(clay(screen, step, light=-36 * side))
                mask = screen.hit >= 0
            else:
                mask = (
                    raster(plane.clip(lens.project(v)), pose.tri, *plane.size)[0] >= 0
                )
            edge.append(ps.boundary(mask, side))
        for index in range(1, len(edge)):
            key = name if index == len(edge) - 1 else name + "_base"
            result = om.measure(edge[0], edge[index], step, inputs["seed"])
            curves[key] = (edge[0], edge[index])
            if pics:
                tiles[key] = [pics[0], pics[index]]
            entries[key] = dict(result, contrast=om.contrast(ref, result))
    return entries, curves, tiles


def sheet(name, out, inp, measures, curves, pictures, mode="recorded"):
    """Overlay alone moves. Crops stay fixed from rest through the complete action."""
    plane = inp["plane"]
    w, h = plane.size
    step = plane.step
    side = inp["side"]
    x0 = np.array([w - 1 if side < 0 else 0, 0])

    def orient(v):
        return x0 + np.asarray(v) * [side, 1] / step

    ref = measures["photo"]["rest"]
    seed = orient(ref["nose"]) if ref else np.array([w * 0.5, h * 0.25])
    wh = np.array([423, 655])
    corner = np.clip(
        np.rint(seed + [-side * 118, 196] - wh * 0.5), 0, np.array([w, h]) - wh
    ).astype(int)
    width, height = 252, 390

    def mark(point):
        return (orient(point) - corner + 0.5) * (width / wh[0]) - 0.5

    def draw_point(b, p, color):
        x, y = p
        b.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color, outline=BG, width=1)

    def tile(key, i):
        area = (*corner, *(corner + wh))
        pic = (
            pictures[key][i]
            .crop(area)
            .resize((width, height), Image.Resampling.LANCZOS)
        )
        b = ImageDraw.Draw(pic)
        line = curves[key][0]
        nn = np.arange(len(line))
        rows = nn[
            np.isfinite(line) & (nn > corner[1] + 18) & (nn < corner[1] + wh[1] - 17)
        ]
        trace = [mark([step * line[j], j * step]) for j in rows]
        if len(trace) > 1:
            b.line([tuple(p) for p in trace], fill=AMBER, width=2)
        m = measures[key]
        a = m["rest"]
        if a:
            b.line(
                [tuple(mark(a[prop])) for prop in ("nose", "chin")], fill=INK, width=1
            )
            for prop in ("nose", "upper", "lower", "chin"):
                draw_point(b, mark(a[prop]), AMBER)
        if i and m["pose"]:
            for prop in ("nose", "upper"):
                p = mark(m["pose"][prop])
                if a:
                    b.line((tuple(mark(a[prop])), tuple(p)), fill=BG, width=2)
                draw_point(b, p, MINT)
        return pic

    board = Image.new("RGB", (4 * (width + 9) + 14, height + 196), BG)
    b = ImageDraw.Draw(board)
    label(
        b,
        (12, 10),
        name.replace("_", "    /    ").capitalize()
        + "    /    Upper lip in the resting head frame",
        21,
        INK,
        True,
    )
    label(b, (12, 48), "Neutral outline", 16, AMBER, True)
    label(b, (181, 48), "Active lip and nose", 16, MINT, True)
    label(
        b,
        (387, 48),
        "White joins the neutral nose and chin. One fixed crop.",
        16,
        MUTED,
    )
    parts = (
        ("photo", 0, "Rest reference"),
        (mode, 0, "Rest sculpt"),
        ("photo", 1, "Active reference"),
        (mode, 1, "Active sculpt"),
    )
    for j, (key, i, title) in enumerate(parts):
        x = 11 + j * (width + 9)
        label(b, (x, 81), title, 17, INK, True)
        board.paste(tile(key, i), (x, 110))
        m = measures[key]
        if m["main"]:
            g = m["main"]
            if not i:
                a = f"Lip to line    {g['neutral']:+.1f} mm"
                c = f"Lower lip    {g['lower']:+.1f} mm"
            else:
                a = f"Lift    {g['rise']:+.1f}     Back    {g['back']:+.1f}"
                c = f"Nose back    {-g['nose_dx']:+.1f} mm"
            label(b, (x, height + 120), a, 16, MINT if i else AMBER, True)
            label(b, (x, height + 151), c, 16, MUTED)
        if not m["complete"]:
            label(b, (x, height + 173), "Insufficient coverage", 14, AMBER)
    board.save(out / (name + ".jpg"), quality=96, subsampling=0)
    return board


def layers(name, out, inp, measures, curves, pictures, mode="recorded"):
    step = inp["plane"].step
    side = inp["side"]
    width, height = 323, 373
    row = Image.new("RGB", ((width + 9) * 3 + 15, height + 207), BG)
    b = ImageDraw.Draw(row)
    label(
        b,
        (12, 11),
        name.replace("_", "    /    ").capitalize()
        + "    /    From controls to the complete expression",
        21,
        INK,
        True,
    )
    label(b, (12, 49), "Neutral crest", 16, AMBER, True)
    label(b, (183, 49), "Active crest", 16, MINT, True)
    label(b, (341, 49), "One scale and fixed camera per column", 16, MUTED)
    ref = measures["photo"]["rest"]
    w, h = inp["plane"].size

    def at(v):
        x, y = np.array(v) / step
        return np.array([x if side > 0 else w - 1 - x, y])

    wh = np.array([358, 414])
    center = (
        at(ref["nose"]) + np.array([-side * 108.0, 123.0])
        if ref
        else [w * 0.5, h * 0.4]
    )
    ul = np.clip(np.rint(center - wh * 0.5), 0, [w - wh[0], h - wh[1]]).astype(int)
    for i, (tag, title) in enumerate(
        [
            ("photo", "Reference"),
            (mode + "_base", "Detail control off"),
            (mode, "Complete"),
        ]
    ):
        x = 12 + (width + 9) * i
        label(b, (x, 80), title, 17, INK, True)
        pic = (
            pictures[tag][-1]
            .crop((*ul, *(ul + wh)))
            .resize((width, height), Image.Resampling.LANCZOS)
        )
        d = ImageDraw.Draw(pic)
        rec = measures[tag]

        def to(v):
            return (at(v) - ul + 0.5) * np.array([width, height]) / wh - 0.5

        if rec["main"]:
            for part in ("upper", "nose"):
                start, end = [to(rec[f][part]) for f in ("rest", "pose")]
                d.line([tuple(start), tuple(end)], fill=INK, width=3)
                for (u, v), col in zip([start, end], [AMBER, MINT]):
                    d.ellipse(
                        (u - 5, v - 5, u + 5, v + 5), fill=col, outline=BG, width=2
                    )
            v = rec["main"]
            label(
                b,
                (x, height + 120),
                f"Back   {v['back']:+.1f}      Lift   {v['rise']:+.1f} mm",
                17,
                MINT,
                True,
            )
            label(
                b, (x, height + 150), f"Nose back   {-v['nose_dx']:+.1f} mm", 16, MUTED
            )
        if not rec["complete"]:
            label(b, (x, height + 175), "Insufficient coverage", 14, AMBER)
        row.paste(pic, (x, 107))
    row.save(out / (name + "_layers.jpg"), quality=96, subsampling=0)


def ablation(master, actions, level):
    import bpy
    from perform import change

    for act, p in performance(master, actions, level):
        keys = bpy.data.objects["Master"].data.shape_keys.key_blocks
        base = read(HOME / master / "recipes.json")["options"]["src"]
        with np.load(HOME / valid(base) / "basis.npz") as m:
            offset = np.array([0, m["ground"], 0])
        neutral = change(keys, {})[p.source_indices] + offset
        control = "Detail " + act.title()
        if p.recipe.get(control) != 1.0:
            raise ValueError("Check detail control")
        raw = (
            change(keys, {k: v for k, v in p.recipe.items() if k != control})[
                p.source_indices
            ]
            + offset
        )
        final = change(keys, p.recipe)[p.source_indices] + offset
        if max(np.max(abs(final - p.action)), np.max(abs(neutral - p.neutral))) > 0.003:
            raise ValueError("Check expression replay")
        yield act, p, [p.neutral, raw, p.action]


def run(
    tag,
    master="teeth2",
    setting="origin2",
    skull_tag="skullcheck3",
    shared="commonfix1",
    level=1,
    gate=False,
):
    if level not in (1, 2):
        raise ValueError("Check resolution")
    tick = monotonic()
    info, cal, records, skull = evidence(setting, skull_tag, shared)
    out = CACHE / valid(tag)
    rules = contract([Path(__file__), Path(ps.__file__), Path(om.__file__)])
    out.mkdir()
    details = dict(
        level=level,
        actor=info["actor"],
        master=valid(master),
        cases={},
        cameras=signature(info["calibration"]),
        setting=setting,
    )
    hold = False
    for act, pose, steps in ablation(
        master, ["smile", "bite", "aa", "ee", "labial"], level
    ):
        if act == "smile":
            details.update(asset=pose.sha)
            log = Record(
                info["actor"],
                master + "_l" + str(level),
                pose.sha,
                "fit",
                "crest",
                rules,
            )
        if pose.sha != details["asset"]:
            raise ValueError("Asset changed")
        for k in ("left", "right"):
            if act != "smile" and act not in skull["pairs"][k]["tests"]:
                continue
            name = act + "_" + k
            inp = inputs(records[k], skull, k, act)
            if inp is None:
                raise ValueError("Unregistered " + name)
            measures, curves, pictures = readings(inp, pose, steps, cal, k)
            sheet(name, out, inp, measures, curves, pictures)
            layers(name, out, inp, measures, curves, pictures)
            receipt = dict(
                images=inp["receipts"],
                pitch=inp["plane"].pitch,
                step=inp["plane"].step,
                center=inp["plane"].center.tolist(),
                size=inp["plane"].size,
            )
            src = [details["cameras"], receipt]
            case = log.case(
                act, k, src, plate=name + ".jpg", detail=name + "_layers.jpg"
            )
            details["cases"][name] = dict(measures=measures, receipt=receipt)
            for mode, s in measures.items():
                if mode == "photo":
                    continue
                for field in (
                    "neutral",
                    "lower",
                    "active",
                    "back",
                    "rise",
                    "to_chord",
                    "along_chord",
                    "nose_dx",
                    "nose_dy",
                    "neutral_span",
                    "active_span",
                ):
                    row = s["contrast"][field] if s["contrast"] else None
                    status = (
                        "insufficient"
                        if row is None
                        else (
                            "failed"
                            if row["low"] > 1.0 or row["high"] < -1.0
                            else "check"
                        )
                    )
                    if not mode.endswith("_base") and status != "check":
                        hold = True
                    log.add(
                        case,
                        mode,
                        field,
                        status,
                        "mm",
                        error=abs(row["error"]) if row else None,
                        coverage=int(bool(row)),
                        tolerance=0.24,
                        details=dict(
                            observed=measures["photo"]["main"],
                            render=s["main"],
                            contrast=row,
                        ),
                    )
            print(
                name,
                [
                    (
                        k,
                        (
                            np.round(
                                [
                                    v["main"][f]
                                    for f in ("neutral", "rise", "back", "nose_dx")
                                ],
                                2,
                            ).tolist()
                            if v["complete"]
                            else None
                        ),
                    )
                    for k, v in measures.items()
                    if k in ("photo", "recorded_base", "recorded")
                ],
                flush=True,
            )
    details["hold"] = hold
    details["elapsed"] = round(monotonic() - tick, 2)
    write(out / "motion.json", details)
    log.save(out, sha=checksum(out / "motion.json"), hold=hold)
    print("Elapsed", details["elapsed"], flush=True)
    if gate and hold:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--master", default="teeth2")
    cli.add_argument("--setting", default="origin2")
    cli.add_argument("--skull-tag", default="skullcheck3")
    cli.add_argument("--shared", default="commonfix1")
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
