"""Run the same ordinal test on labelled teeth and on unlabelled photos.
A control is a fixed rigid CAD surface in known cameras, never a new asset.
"""

import argparse
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from archive101 import CACHE
from target import read, write
from cache100 import valid
from face_angles import recorded
from registered import performance
from plates import label, INK, BG, MINT, AMBER, MUTED
from inspection.crown_address import crown_ids
from inspection.arch_bundle import projected, archfit, side_index
from inspection.tooth_junctions import junction, track_name
from inspection.plane import Plane
from inspection.records import checksum
from inspection.rank_guard import alternative, sensitivity, gate as qualify
from shared_camera import ORDER, head, evidence
from seam_control import control, regions
from raster import raster


def take(c, v, t, ids, anchor, factor):
    pitch = 1.0 / c.focal
    plane = Plane(
        c.project(anchor)[:2], pitch, (496 * factor, 204 * factor), pitch / factor
    )
    xyz = plane.clip(c.project(v))
    hit = raster(xyz, t, *plane.size)[0]
    tags = np.where(hit >= 0, ids[hit], 0)
    seats = {}
    at = {}
    for j in range(-4, 5):
        a, b = regions(j)
        hits = [
            junction(tags == a, tags == b, slack / plane.step)
            for slack in (0.32, 0.64, 1.12)
        ]
        hits = [x for x in hits if x is not None]
        if len(hits) < 2:
            continue
        point = np.median(hits, axis=0)
        site = track_name(j)
        seats[site] = (
            (point + 0.5) * plane.step / plane.pitch
            - np.array(plane.size) * 0.5 / factor
            + plane.center
        )
        at[site] = point
    return seats, at, tags


def mount(pose, fit):
    groups = crown_ids(pose)
    t = pose.tri[pose.part == 5]
    ids = groups[pose.part == 5]
    if set(ids) != set(range(-7, 8)) - {0}:
        raise ValueError("Check upper arch")
    last = control(pose.neutral, t, ids)
    p = pose.action
    pivot = np.mean(list(last.values()), axis=0)
    xy = np.mean([fit["tracks"][k] for k in last], axis=0)
    forward = recorded("angles")[2]["front"].R.T
    v = (p - pivot) @ forward + xy
    test = np.unique(t)
    if np.max(np.linalg.norm(p[test] - pose.neutral[test], axis=1)) > 0.003:
        raise ValueError("Upper arch moved")
    return v, t, ids, xy, {k: (pt - pivot) @ forward + xy for k, pt in last.items()}


def shift(probe, k):
    side = "L" if k == "left" else "R"
    if set(probe[k]) != {side + str(i) for i in range(1, 4)}:
        raise ValueError("Need three contacts")
    return {
        **probe,
        k: {alternative(j, k): v for j, v in probe[k].items()},
    }


def fixed(scene, c, pts):
    result = {}
    for side in ["ordinal", "left", "right"]:
        data = pts if side == "ordinal" else shift(pts, side)
        a = archfit(c, data)
        result[side] = dict(arc=projected(c, a, data), free=scene.score(data, c))
    return result


def render_test(pose, fit, cameras, measured, factor=2):
    v, t, ids, anchor, sites = mount(pose, fit)
    details = {}
    aligned = {}
    ideal = {}
    for k, c in cameras.items():
        seats, xy, tags = take(c, v, t, ids, anchor, factor)
        selected = {j: seats[j] for j in measured[k] if j in seats}
        details[k] = (tags, xy)
        aligned[k] = selected
        ideal[k] = {j: c.project(sites[j])[:2] for j in selected}
        print(k, sorted(selected), sorted(set(measured[k]) - set(selected)), flush=True)
    return details, aligned, ideal


def brief(r):
    return {
        k: [round(row[m]["total"]["rms"], 2) for m in ["arc", "free"]]
        for k, row in r.items()
    }


def rank_test(h, c, obs, targets):
    detail = {}
    for variant in ["ordinal", "left", "right"]:
        case = obs if variant == "ordinal" else shift(obs, variant)
        new, sites, row = h.fit(case)
        lens_motion = {}
        for view in ORDER:
            prior = c[view]
            after = new[view]
            lens_motion[view] = dict(
                yaw=float(row["angles"][ORDER.index(view)][0]),
                scale_change=float(after.focal / prior.focal - 1.0),
            )
        detail[variant] = dict(
            fit=row, cameras=lens_motion, expected=projected(new, sites, targets)
        )
    return detail


def show(out, layers, obs, results, title):
    width = 468
    dy = 199
    board = Image.new("RGB", (2 * width + 46, 134 + dy * len(ORDER)), BG)
    b = ImageDraw.Draw(board)
    label(b, (14, 9), title + "    /    Known upper teeth", 21, INK, True)
    label(b, (14, 45), "Same visible gaps", 16, MINT, True)
    label(b, (237, 45), "3D prediction", 16, AMBER, True)
    label(b, (472, 45), "Both fits may recalibrate all five views", 16, MUTED)
    for i, (tag, name) in enumerate(
        [("ordinal", "Correct indices"), ("left", "Left shifted by one")]
    ):
        x = 14 + (width + 14) * i
        fit = results[tag]["fit"]
        rms = fit["teeth"]["total"]["rms"]
        label(b, (x, 77), f"{name}     /     {rms:.3f} px RMS", 19, INK, True)
        for j, k in enumerate(ORDER):
            y = 117 + j * dy
            ids, xy = layers[k]
            scale = width / ids.shape[1]
            colors = np.array(
                [
                    BG,
                    (232, 233, 215),
                    (161, 190, 204),
                    (202, 158, 124),
                    (127, 164, 170),
                    (174, 151, 192),
                    (122, 132, 147),
                    (160, 149, 140),
                ],
                dtype="B",
            )
            rgb = colors[abs(ids)]
            rgb[ids < 0] = (rgb[ids < 0] * np.array([0.78, 0.93, 0.95])).astype("B")
            h = round(scale * ids.shape[0])
            tile = Image.fromarray(rgb).resize((width, h), Image.Resampling.LANCZOS)
            pen = ImageDraw.Draw(tile)
            for key in obs[k]:
                code = key
                if k == "left" and tag == "left":
                    code = "M" if key == "L1" else "L" + str(int(key[1]) - 1)
                a, c = (np.array(xy[key]) + 0.5) * scale - 0.5
                t, u = np.array(fit["teeth"]["errors"][k][code]) * (
                    ids.shape[1] / 496
                ) * scale + [a, c]
                pen.line((a, c, t, u), fill=BG, width=4)
                pen.line((a, c, t, u), fill=AMBER, width=2)
                pen.ellipse((t - 5, u - 5, t + 5, u + 5), outline=BG, width=4)
                pen.ellipse((t - 4, u - 4, t + 4, u + 4), outline=AMBER, width=2)
                pen.ellipse((a - 3, c - 3, a + 3, c + 3), outline=BG, fill=MINT)
                if k == "left":
                    end = np.array([width * 0.5 + 66 * (side_index(key) - 2.5), h - 24])
                    pen.line((a, c + 7, *end), fill=MUTED, width=1)
                    label(
                        pen,
                        (end[0] - 9, end[1] + 1),
                        code,
                        15,
                        AMBER if i else MINT,
                        True,
                    )
            board.paste(tile, (x, y))
            label(
                b,
                (x + 4, y),
                k + "    " + f'{fit["teeth"]["by_view"][k]["rms"]:.2f} px',
                15,
                INK,
            )
    board.save(out / (title + ".jpg"), quality=97, subsampling=0)


def examine(h, archive, samples, frozen, refits, known):
    arms = dict(fixed={k: d["arc"] for k, d in frozen.items()}, refit=refits)
    for name in ("head_only", "bite_only"):
        entry = archive["variants"][name]
        lenses = h.scene.lenses(np.array(entry["values"]))
        arms[name] = {k: d["arc"] for k, d in fixed(h.scene, lenses, samples).items()}
    return {
        side: sensitivity(arms, side, ground_truth=known) for side in ("left", "right")
    }


def decisions(out, tests):
    names = ["fixed", "refit", "head_only", "bite_only"]
    rows = list(tests)
    board = Image.new("RGB", (1120, 126 + len(rows) * 142), BG)
    b = ImageDraw.Draw(board)
    label(
        b,
        (12, 10),
        "Left profile    /    Smaller errors can select the wrong tooth",
        22,
        INK,
        True,
    )
    label(
        b,
        (12, 46),
        "Each pair shows original and shifted labels for the same 24 gaps. Values are RMS errors in pixels.",
        17,
        MUTED,
    )
    for j, title in enumerate(
        ["Fixed cameras", "Recalibrated", "Head only", "Head and bite"]
    ):
        label(b, (196 + j * 227, 83), title, 18, INK, True)
    for i, k in enumerate(rows):
        y = 119 + i * 142
        rec = tests[k]["left"]
        b.line((12, y - 8, 1108, y - 8), fill=(43, 54, 64), width=1)
        label(b, (12, y + 5), "Reference" if k == "photos" else k, 18, INK, True)
        label(
            b, (12, y + 37), "IDs unknown" if k == "photos" else "IDs known", 16, MUTED
        )
        label(
            b,
            (12, y + 74),
            rec["status"].upper(),
            15,
            AMBER if rec["status"] == "hold" else MINT,
            True,
        )
        for j, name in enumerate(names):
            v = rec["comparisons"][name]
            x = 196 + j * 227
            for index, tag in enumerate(["ordinal", "shifted"]):
                n = v[tag]
                top = y + index * 33
                col = MINT if tag == "ordinal" else AMBER
                b.rectangle((x, top + 6, x + int(n * 9), top + 16), fill=col)
                label(b, (x + 134, top), f"{n:.2f}", 16, col)
            err = v["winner"] == "shifted"
            title = "Shifted" if err else "Original"
            if err and k != "photos":
                title = "Wrong ID wins"
            label(b, (x, y + 79), title, 16, AMBER if err else INK, True)
    board.save(out / "ranks.jpg", quality=97, subsampling=0)


def run(
    tag,
    shared="cameraone4",
    level=1,
    factor=2,
    masters=("rimclean1", "teeth2"),
    gate=False,
):
    tick = monotonic()
    path = CACHE / valid(shared) / "shared.json"
    archived = read(path)
    book = evidence(**archived["inputs"])
    if book["receipts"] != archived["receipts"]:
        raise ValueError("Check upstream evidence")
    if not (level in (1, 2) and factor in (1, 2, 3)):
        raise ValueError("Check precision")
    h = head(book, archived["focal"], archived["profile"])
    fit = archived["fit"]
    c = h.scene.lenses(np.array(fit["values"]))
    out = CACHE / valid(tag)
    out.mkdir()
    shots = book["smile"]
    original = fixed(h.scene, c, shots)
    data = dict(
        shared=checksum(path), master={}, level=level, factor=factor, source=original
    )
    refits = {
        "ordinal": fit["teeth"],
        **{k: v["teeth"] for k, v in archived["alternate"].items()},
    }
    tests = {"photos": examine(h, archived, shots, original, refits, False)}
    for nm in masters:
        _, pose = next(performance(nm, ["smile"], level))
        layers, obs, material = render_test(pose, fit, c, shots, factor)
        miss = {k: sorted(set(shots[k]) - set(obs[k])) for k in ORDER}
        if any(miss.values()):
            raise ValueError("Different visible support " + str(miss))
        for k, r in obs.items():
            for j in r:
                if np.linalg.norm(r[j] - material[k][j]) > 160.0:
                    raise ValueError("Check material identity")
        frozen = fixed(h.scene, c, obs)
        truth = fixed(h.scene, c, material)
        if truth["ordinal"]["free"]["total"]["max"] > 1.0e-4:
            raise ValueError("Failed rigid projection")
        results = rank_test(h, c, obs, obs)
        print(
            nm,
            brief(frozen),
            [round(x["fit"]["teeth"]["total"]["rms"], 4) for x in results.values()],
        )
        tests[nm] = examine(
            h,
            archived,
            obs,
            frozen,
            {k: v["fit"]["teeth"] for k, v in results.items()},
            True,
        )
        show(out, layers, obs, results, nm)
        data["master"][nm] = dict(
            sha=pose.sha,
            material=truth,
            visible=frozen,
            refit=results,
            sample={k: {j: v.tolist() for j, v in r.items()} for k, r in obs.items()},
        )
    data["ranks"] = tests
    data["decision"] = qualify(archived, tests)
    decisions(out, tests)
    data["seconds"] = round(monotonic() - tick, 2)
    write(out / "replay.json", data)
    print(tag, data["decision"]["status"], data["seconds"], flush=True)
    if gate and data["decision"]["status"] != "checked":
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--shared", default="cameraone4")
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument("--factor", type=int, default=2)
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
