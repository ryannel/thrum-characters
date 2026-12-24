"""What can relensing alone fix? Reopen the frozen character and measure profiles.

One head per trial, with the same cameras at rest, smile and bite. The
new mouth diagnostic is independent of registration offsets and individual
crown numbers. Check older labels separately.
"""

import argparse
from pathlib import Path
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
import cv2

from archive101 import CACHE
from cache100 import valid
from target import read, write
from face_angles import recorded
from registered import performance
from crown_contours import photographs
from shared_camera import ORDER, head, evidence
from tooth_address import readings
from pupil_check import plate
from harness.stage import invert, apply
from inspection import rig_projection as rp, profile_span as ps
from inspection.records import Record, contract, checksum
from inspection.projection import draw
from inspection.crown_address import crown_ids
from inspection.visibility import dice
from plates import label, clay, MINT, AMBER, INK, BG, MUTED
from raster import raster

TITLES = {
    "recorded": "Previous",
    "neutral": "Neutral views",
    "shared": "Shared lenses",
    "individual": "Upper head",
    "combined": "Joint start",
}


class Crop:
    def __init__(self, img, pad=0):
        self.mat = invert(img["affine"])
        self.mat[1, 2] += pad
        self.size = img["rgb"].shape[1], img["rgb"].shape[0] + pad

    def clip(self, xyz):
        return np.column_stack([apply(self.mat, xyz[:, :2]), xyz[:, 2]])


def expanded(d, skull, k, act):
    pic, warp, sha = plate(skull, k, act)
    pad = round(41.6 / d["step"])
    plane = Crop(d, pad)
    transform = plane.mat @ np.vstack([warp, [0, 0, 1]])
    rgb = cv2.warpAffine(pic, transform, plane.size, flags=cv2.INTER_LINEAR)
    if np.mean(abs(rgb[pad:].astype(int) - d["rgb"].astype(int))) > 0.04:
        raise ValueError("Check registration against original crop")
    return rgb, plane, pad


def source(arc):
    book = evidence(**arc["inputs"])
    if book["receipts"] != arc["receipts"]:
        raise ValueError("Different input evidence")
    net = read(CACHE / valid(arc["inputs"]["network"]) / "network.json")
    cap = CACHE / valid(net["capture"]) / "capture.json"
    if checksum(cap) != net["source"] or read(cap)["split"] != "fit":
        raise ValueError("Check development capture")
    cfg, _, shots = readings(net["capture"])
    actors = {cfg["cases"][k]["info"]["actor"] for k in shots}
    if len(actors) != 1:
        raise ValueError("Check split")
    images = photographs(net, book["registration"], shots)
    for name, d in images.items():
        d["masks"] = {
            t: getattr(shots[name][1]["upper_teeth"], t)
            for t in ("core", "likely", "possible")
        }
    return book, net, images, actors.pop()


def residual(cameras, refs, pose, centres):
    values = {}
    for k, c in cameras.items():
        p, d = refs[k].residual(c, pose.neutral, pose.tri)
        dist = np.linalg.norm(c.project(p)[:, :2] - d, axis=1)
        eyes = {
            tag: float(np.linalg.norm(c.project(centres[i])[:2] - refs[k].eyes[tag]))
            for i, tag in enumerate(("eyeR", "eyeL"))
            if tag in refs[k].eyes
        }
        values[k] = dict(
            upper_px=float(dist.mean()),
            p90_px=float(np.percentile(dist, 90)),
            pupils_px=eyes,
        )
    return values


def calibrate(book, arc, pose, records):
    h = head(book, arc["focal"], arc["profile"])
    spec, _, prior = recorded(records)
    original = {k: prior[k] for k in ORDER}
    for k, v in original.items():
        if (
            spec["records"][k]["photo"]
            != book["registration"][k]["tests"]["neutral"]["live_sha"]
        ):
            raise ValueError("Check prior frames")
    centres = rp.pupils(pose)
    refs = {
        k: rp.Silhouette(
            m["fg"],
            m["sz"][0] / m["fg"].shape[1],
            m["mk"][4, 1] + 12.0,
            book["eyes"][k],
        )
        for k, m in book["data"].items()
    }

    def initial(fit):
        lenses = h.scene.lenses(np.asarray(fit["values"]))
        eyes = np.array([fit["tracks"][j] for j in ("eyeR", "eyeL")])
        return rp.initialize(lenses, prior["front"], centres, eyes)

    def refine(c, r, weight, steps):
        return rp.fit(
            c, r, pose.neutral, pose.tri, centres, eye_weight=weight, iterations=steps
        )

    modes = {"recorded": original}
    adjustments = {"recorded": {}}
    joint = initial(arc["fit"])
    for name, c in (
        ("neutral", initial(arc["variants"]["head_only"])),
        ("shared", joint),
    ):
        modes[name], adjustments[name] = refine(c, refs, 0.25, 9)
    for name, c in (("individual", original), ("combined", joint)):
        modes[name] = {}
        adjustments[name] = {}
        for k, l in c.items():
            lens, update = refine({k: l}, {k: refs[k]}, 0.35, 12)
            modes[name][k] = lens[k]
            adjustments[name][k] = update
    results = {}
    for name, c in modes.items():
        metrics = residual(c, refs, pose, centres)
        params = {
            k: {p: np.asarray(u).tolist() for p, u in vars(lens).items()}
            for k, lens in c.items()
        }
        results[name] = dict(metrics=metrics, update=adjustments[name], lenses=params)
        print(
            name,
            "head px",
            round(np.mean([m["upper_px"] for m in metrics.values()]), 2),
            flush=True,
        )
    return modes, results


def metrics(view, pose, lens, plane, slots, d):
    upper = pose.part == 5
    hit = raster(plane.clip(lens.project(pose.action)), pose.tri[upper], *plane.size)[0]
    names = np.where(hit >= 0, slots[upper][hit], 0)
    live = np.where(view.part == 5, slots[view.hit], 0)
    visible = np.isin(view.part, [5, 6, 7, 8])
    opening = d["mask_opening"]
    gt = d["mask_upper_teeth"]

    def score(pred):
        expected = 0
        count = 0
        for i, j in enumerate(d["ids"]):
            if not j or abs(j) > 3:
                continue
            m = d["likely"][i]
            expected += np.count_nonzero(m & (pred == j))
            count += np.count_nonzero(m)
        return expected / count if count else None

    return dict(
        covered=dice(gt, opening & (hit >= 0)),
        upper=dice(gt, live != 0),
        addressed=score(names),
        visible=score(live),
        opening=dice(visible, opening),
    )


def profiles(photo, plane, pad, d, pose, modes, side):
    extended = {k: np.pad(v, ((pad, 0), (0, 0))) for k, v in d["masks"].items()}
    raw = ps.check(photo, extended, side, d["step"])
    images = {"photo": Image.fromarray(photo)}
    spans = {"photo": raw}
    for name, lens in modes.items():
        screen = draw(lens, plane, pose.action, pose.tri, pose.part)
        images[name] = clay(screen, d["step"], light=-36 * side)
        s = ps.check(screen.hit >= 0, {"likely": screen.part == 5}, side, d["step"])
        spans[name] = dict(s, comparison=ps.separation(raw, s))
    return spans, images


def overview(out, boards):
    labels = {"photo": "Reference", **TITLES}
    views = (
        ("profiles", ("photo", "recorded", "individual"), 358, 181),
        ("variants", tuple(labels), 234, 280),
    )
    for title, columns, w, h in views:
        dy = h + 87
        board = Image.new(
            "RGB", (14 + (w + 10) * len(columns), 98 + dy * len(boards) + 36), BG
        )
        b = ImageDraw.Draw(board)
        label(
            b,
            (12, 10),
            "How far does the upper lip project beyond the teeth?",
            23,
            INK,
            True,
        )
        label(b, (12, 48), "Upper lip", 16, MINT, True)
        label(b, (135, 48), "Leading upper tooth", 16, AMBER, True)
        label(
            b, (365, 48), "Horizontal separation on the image, in nominal mm", 16, MUTED
        )
        for j, key in enumerate(columns):
            label(b, (12 + j * (w + 10), 81), labels[key], 17, INK, True)
        for row, (name, (spans, images, side)) in enumerate(boards.items()):
            y = 112 + row * dy
            for j, key in enumerate(columns):
                record = spans[key]
                m = record["main"]
                x = 12 + j * (w + 10)
                if m is None:
                    label(b, (x, y + 40), "Insufficient view", 15, AMBER)
                    continue
                pic = images[key]
                if title == "profiles":
                    dims = np.array([354, 179])
                    focus = np.array(m["lip"]) + np.array([-side * 82, 49])
                else:
                    dims = np.array([334, 400])
                    focus = np.array(m["lip"]) + np.array([-side * 34, -35])
                ul = np.rint(
                    np.clip(focus - dims * 0.5, 0, np.array(pic.size) - dims)
                ).astype(int)
                tile = pic.crop((*ul, *(ul + dims))).resize(
                    (w, h), Image.Resampling.LANCZOS
                )
                pen = ImageDraw.Draw(tile)

                def point(k):
                    return (np.array(m[k]) - ul + 0.5) * np.divide([w, h], dims) - 0.5

                a, c = point("lip"), point("upper")
                mark = (a[1] + c[1]) * 0.5
                pen.line(
                    (a[0], a[1], a[0], mark, c[0], mark, c[0], c[1]), fill=BG, width=3
                )
                pen.line(
                    (a[0], a[1], a[0], mark, c[0], mark, c[0], c[1]), fill=INK, width=1
                )
                for k, color in [("lip", MINT), ("upper", AMBER)] + (
                    [("nose", INK)] if title == "variants" else []
                ):
                    u, v = point(k)
                    pen.ellipse(
                        (u - 5, v - 5, u + 5, v + 5), fill=color, outline=BG, width=2
                    )
                board.paste(tile, (x, y))
                t = name.replace("_", "    /    ").capitalize()
                lo, hi = record["interval"]
                label(
                    b,
                    (x, y + h + 6),
                    f"{m['overhang']:.1f} mm",
                    18,
                    MINT if key == "photo" else INK,
                    True,
                )
                label(b, (x + 104, y + h + 9), f"{lo:.1f} – {hi:.1f}", 15, MUTED)
                label(
                    b,
                    (x, y + h + 34),
                    (
                        t
                        if title == "profiles"
                        else (
                            t
                            if key == "photo"
                            else f"Nose to tooth    {m['nose_to_teeth']:.1f}"
                        )
                    ),
                    16,
                    MUTED,
                )
        label(
            b,
            (12, board.height - 32),
            "Fixed sculpt. Each tile is centred on its own lip. Ranges vary the edge measurement within each image.",
            15,
            MUTED,
        )
        board.save(out / (title + ".jpg"), quality=97, subsampling=0)


def paired(path, d, images, scores, act, k):
    obj = Image.new("RGB", (1150, 574), BG)
    b = ImageDraw.Draw(obj)
    label(
        b,
        (12, 10),
        act.capitalize() + "    /    " + k + "    /    Same sculpt and framing",
        21,
        INK,
        True,
    )
    y, x = np.where(d["mask_opening"])
    center = 0.5 * np.array([x.max() + x.min(), y.min() + y.max()])
    ul = np.clip(
        np.rint(center - [234, 112]), 0, np.array(d["rgb"].shape[1::-1]) - [468, 224]
    ).astype(int)
    for i, tag in enumerate(["photo", *TITLES]):
        x0 = 12 + 380 * (i % 3)
        y0 = 57 + 242 * (i // 3)
        title = "Reference" if tag == "photo" else TITLES[tag]
        label(b, (x0, y0), title, 17, INK, True)
        plate = Image.fromarray(d["rgb"]) if tag == "photo" else images[tag]
        tile = plate.crop((*ul, *(ul + [468, 224]))).resize(
            (368, 176), Image.Resampling.LANCZOS
        )
        obj.paste(tile, (x0, y0 + 27))
        if tag == "photo":
            msg = "All    /    proposed ID    /    opening"
        else:
            score = scores[tag]
            msg = "     /     ".join(
                "–" if score[t] is None else f"{100*score[t]:.1f}%"
                for t in ("upper", "visible", "opening")
            )
        label(b, (x0, y0 + 207), msg, 16, MINT if tag == "photo" else INK)
    label(
        b,
        (12, 544),
        "All upper teeth and opening use Dice. ID is the fraction of labelled pixels covered by the proposed tooth.",
        15,
        MUTED,
    )
    obj.save(path, quality=96, subsampling=0)


def record(log, act, k, result, net, shared):
    case = log.case(
        act,
        k,
        [shared, net["photos"][act + "_" + k]],
        plate=act + "_" + k + ".jpg",
        **(dict(detail="profiles.jpg") if "profile" in result else {}),
    )
    for mode, scores in result["scores"].items():
        for key, value in scores.items():
            log.add(
                case,
                mode,
                key,
                "check" if value is not None else "insufficient",
                "fraction",
                error=None if value is None else float(1.0 - value),
                tolerance=0.01,
                coverage=int(value is not None),
            )
        if "profile" in result:
            v = result["profile"]
            test = v[mode]["comparison"]
            status = (
                "insufficient"
                if not test
                else (
                    "failed" if test["minimum"] > 0 or test["maximum"] < 0 else "check"
                )
            )
            log.add(
                case,
                mode,
                "overhang",
                status,
                "mm",
                error=abs(test["excess"]) if test else None,
                coverage=int(bool(test)),
                tolerance=0.16,
                details=dict(
                    reference=v["photo"]["main"],
                    render=v[mode]["main"],
                    comparison=test,
                ),
            )


def run(tag, shared="commonfix1", master="teeth2", level=1, gate=False):
    if level not in (1, 2):
        raise ValueError("Check subdivision")
    tick = monotonic()
    path = CACHE / valid(shared) / "shared.json"
    arc = read(path)
    book, net, frames, actor = source(arc)
    skull = read(CACHE / valid(net["skull"]) / "pairs.json")
    out = CACHE / valid(tag)
    out.mkdir()
    rules = contract([Path(__file__), Path(ps.__file__), Path(rp.__file__)])
    details = dict(
        shared=checksum(path), level=level, actor=actor, master=master, cases={}
    )
    boards = {}
    hold = False
    for act, pose in performance(valid(master), ["smile", "bite"], level):
        if act == "smile":
            cameras, fit = calibrate(book, arc, pose, net["records"])
            details.update(asset=pose.sha, calibration=fit)
            log = Record(
                actor, master + "_l" + str(level), pose.sha, "fit", "profile", rules
            )
            slots = crown_ids(pose)
        if pose.sha != details["asset"]:
            raise ValueError("Asset changed")
        for k in ORDER:
            name = act + "_" + k
            if name not in frames:
                continue
            d = frames[name]
            plane = Crop(d)
            entry = {}
            panels = {}
            current = {mode: c[k] for mode, c in cameras.items()}
            for mode, lens in current.items():
                screen = draw(lens, plane, pose.action, pose.tri, pose.part)
                entry[mode] = metrics(screen, pose, lens, plane, slots, d)
                panels[mode] = clay(screen, d["step"], light=36 if k == "left" else -36)
            paired(out / (name + ".jpg"), d, panels, entry, act, k)
            result = dict(scores=entry)
            if k in ("left", "right"):
                side = -1 if k == "left" else 1
                photo, plane, pad = expanded(d, skull, k, act)
                spans, images = profiles(photo, plane, pad, d, pose, current, side)
                boards[name] = (spans, images, side)
                result["profile"] = spans
                print(
                    name,
                    [
                        (
                            k,
                            (
                                None
                                if r["interval"] is None
                                else np.round(r["interval"], 2).tolist()
                            ),
                        )
                        for k, r in spans.items()
                    ],
                    flush=True,
                )
                for key in current:
                    c = spans[key]["comparison"]
                    if c is None or c["minimum"] > 0.0 or c["maximum"] < 0.0:
                        hold = True
            details["cases"][name] = result
            record(log, act, k, result, net, details["shared"])
    overview(out, boards)
    details["hold"] = hold
    details["elapsed"] = round(monotonic() - tick, 2)
    write(out / "placement.json", details)
    log.save(out, sha=checksum(out / "placement.json"), hold=hold)
    print("Elapsed", details["elapsed"], flush=True)
    if gate and hold:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--shared", default="commonfix1")
    cli.add_argument("--master", default="teeth2")
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
