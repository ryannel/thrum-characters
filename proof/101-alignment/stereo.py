"""Audit incompatible details across views on a fixed geometric scaffold."""

from time import monotonic
import argparse
import numpy as np
from PIL import Image, ImageDraw
from dataclasses import dataclass
from skin_tracks import actor, fixture, zone, patch
from registered import registered
from windows import crop
from inspection.parallax import reproject, epipolar, signals, depth_test
from inspection.measure import support
from cache100 import valid
from target import write
from archive101 import CACHE
from plates import label, BG, MUTED, AMBER, INK
from inspection.records import Record, contract, signature
from pathlib import Path
from cache100 import ROOT


@dataclass
class Camera:
    lens: object
    plane: object
    observations: list
    images: list
    views: list
    marks: list
    sources: list


def prepare(frame, region, pixels):
    k, angle, row, lens, x, p, _ = frame
    if row.get("rejected") or "marks" not in row:
        raise ValueError("Rejected registration")
    plane = crop(row, region, pixels)
    observations = []
    images = []
    views = []
    marks = []
    sources = []
    for key, sha, transform, name, scaffold in [
        ("ref", "parent", np.eye(2, 3), "neutral", x.neutral),
        ("key", "sha", np.asarray(row["warp"]), "marks", p),
    ]:
        fields, rgb = registered(plane, row[key], transform)
        readings = patch(lens, plane, scaffold + x.seam, x.tri, x.r)[-1]
        images.append(rgb)
        observations.append(fields)
        views.append(readings)
        marks.append(np.asarray(row[name]))
        sources.append(row[sha])
    return Camera(lens, plane, observations, images, views, marks, sources)


def picture(rgb, valid):
    result = np.clip(rgb, 0.0, 255.0).astype("B")
    result[~valid] = (32, 43, 51)
    return Image.fromarray(result)


def turn(n):
    v = np.clip(137.0 + n[:, :, 1] * 775.0, 10.0, 249.0)
    return np.repeat(v[..., None], 3, axis=2)


def test(first, second, region, index, scaffold, scale):
    plane = first.plane
    step = plane.step
    mask = zone(plane.uv(first.marks[0]), region, first.images[0].shape[:2], step)
    if region.endswith("_fold"):
        mask &= zone(plane.uv(first.marks[1]), region, mask.shape, step)
    xyz, available, na, nb, pull = reproject(
        plane,
        second.plane,
        first.lens,
        second.lens,
        first.views[scaffold],
        second.views[scaffold],
        first.observations[index],
        second.observations[index],
    )
    a = first.images[index]
    b = pull(second.images[index])
    A = signals(na, a, available, step, scale)
    B = signals(nb, b, available, step, scale)
    use = support(available, step, 2.4 * scale)
    scores = {}
    for channel in A:
        scores[channel] = depth_test(
            B[channel],
            A[channel],
            use,
            mask,
            first.lens,
            second.lens,
            plane,
            xyz,
            floor=0.004 if channel == "photo" else 0.012,
        )
    shown = [
        picture(a, available),
        picture(b, available),
        picture(turn(A["normal"]), available),
        picture(turn(B["normal"]), available),
    ]
    return scores, shown


def anchors(a, b):
    areas = {
        "outer": [33, 263],
        "inner": [133, 362],
        "brow": [52, 65, 282, 295],
        "nose": [1, 4, 6, 168],
        "corners": [61, 291],
        "lips": [13, 14, 0, 17],
    }
    out = {}
    for i, k in enumerate(["rest", "pose"]):
        err = epipolar(a.plane, a.lens, b.lens, a.marks[i], b.marks[i])
        out[k] = {
            area: [round(float(z), 3) if np.isfinite(z) else None for z in err[ix]]
            for area, ix in areas.items()
        }
    return out


def card(data, title, w=310):
    src = data[0][2][0]
    h = round(w * src.height / src.width)
    row = h + 79
    plate = Image.new("RGB", (4 * (w + 5) + 19, 80 + row * len(data) + 20), BG)
    g = ImageDraw.Draw(plate)
    label(g, (12, 10), title, 21, INK, True)
    for i, name in enumerate(
        [
            "Frontal photo",
            "Second photo projected",
            "Frontal normals",
            "Second normals projected",
        ]
    ):
        label(g, (12 + i * (w + 5), 48), name, 17, MUTED)
    for j, (case, values, images) in enumerate(data):
        y = 76 + j * row
        for i, img in enumerate(images):
            plate.paste(
                img.resize((w, h), Image.Resampling.LANCZOS), (12 + i * (w + 5), y)
            )
        label(g, (12, y + h + 5), case, 16, INK, True)
        for i, channel in enumerate(["photo", "normal"]):
            s = values[channel]
            text = channel.title() + "   ·   " + s["status"].replace("_", " ")
            if "original" in s:
                text += f'      exact {s["original"]:.2f}     depth {s["depth"]:.2f}     free {s["free"]:.2f}'
            label(
                g,
                (12 + 2 * i * (w + 5), y + h + 31),
                text,
                16,
                (
                    AMBER
                    if s["status"] in ["transverse", "ambiguous", "offset_limit"]
                    else MUTED
                ),
            )
    return plate


def run(master, label_name, study, action, regions, angle, level, px, scale):
    tic = monotonic()
    out = CACHE / valid(label_name)
    out.mkdir(exist_ok=False)
    views = ["front", angle or ("turn" if study else "right45")]
    if study:
        name, sha, frames = fixture(study, master, level, [action], views)
    else:
        name, sha, frames = actor(master, level, [action], views, "fit")
    records = list(frames)
    if [v[1] for v in records] != views:
        raise ValueError("Missing or excluded view")
    meta = dict(
        actor=name,
        master=master,
        asset=sha,
        action=action,
        level=level,
        scale_mm=scale,
        pixels=px,
        views=views,
        regions={},
    )
    rules = contract(
        [
            Path(__file__),
            Path(__file__).with_name("skin_tracks.py"),
            *[
                ROOT / "pipeline/inspection" / (m + ".py")
                for m in ("parallax", "coherence", "detail", "projection", "plane")
            ],
        ]
    )
    book = Record(name, master, sha, "fixture" if study else "fit", "parallax", rules)
    for area in regions:
        trial = book.case(
            action,
            views[1] + "-" + area,
            dict(
                views=views,
                scale=scale,
                pixels=px,
                level=level,
                records=[r[2] for r in records],
            ),
            recipe=signature(records[0][-1]),
        )

        try:
            a, b = [prepare(f, area, px) for f in records]
        except ValueError as exc:
            if str(exc) not in {"Rejected registration", "Truncated observation"}:
                raise
            meta["regions"][area] = dict(rejected=str(exc))
            book.cases[trial]["rejected"] = str(exc)
            book.add(
                trial,
                area,
                "normal",
                "rejected",
                "",
                error=None,
                coverage=0.0,
                details=dict(reason=str(exc)),
            )
            print(name, area, exc, flush=True)
            continue
        meta.update(landmarks=anchors(a, b), sources=[a.sources, b.sources])
        data = []
        analysis = {}
        for i, j, tag, kind in [
            (0, 0, "rest", "Rest"),
            (1, 0, "static", "Expression on the resting surface"),
            (1, 1, "moving", "Expression on the posed surface"),
        ]:
            result, imgs = test(a, b, area, i, j, scale)
            data.append((kind, result, imgs))
            analysis[tag] = result
            for channel, item in result.items():
                status = {
                    "weak": "weak",
                    "consistent": "close",
                    "transverse": "failed",
                    "insufficient": "insufficient",
                    "parallel": "insufficient",
                }.get(
                    item["status"], "inspect" if "original" in item else "insufficient"
                )
                err = 1.0 - item["original"] if "original" in item else None
                book.add(
                    trial,
                    area,
                    tag + "_" + channel,
                    status,
                    "",
                    error=err,
                    tolerance=0.07,
                    coverage=item["shift"].get("coverage", 0.0),
                    details=item,
                )
            n = result["normal"]
            print(
                name,
                area,
                tag,
                n["status"],
                *[
                    round(n.get(k, -2.0), 3)
                    for k in ("original", "depth", "free", "cross_mm", "range_mm")
                ],
                flush=True,
            )
        meta["regions"][area] = analysis
        im = card(
            data,
            "   /   ".join((name, action, area.replace("_", " "), views[1]))
            + "      ·      same camera coordinates",
        )
        im.save(out / (area + ".jpg"), quality=96, subsampling=0)
        book.cases[trial]["plate"] = area + ".jpg"
    meta["seconds"] = round(monotonic() - tic, 2)
    write(out / "audit.json", meta)
    book.save(
        out, seconds=meta["seconds"], views=views, landmarks=meta.get("landmarks")
    )
    print(label_name, meta["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label_name")
    cli.add_argument("action")
    cli.add_argument("--study")
    cli.add_argument(
        "--regions", nargs="+", default=["forehead", "right_eye", "right_fold"]
    )
    cli.add_argument("--angle")
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--px", type=int, default=371)
    cli.add_argument("--scale", type=float, default=0.84)
    run(**vars(cli.parse_args()))
