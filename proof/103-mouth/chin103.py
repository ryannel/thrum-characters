"""Separate motion of the jaw from residual soft-tissue movement in profile."""

from time import monotonic
import argparse
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from outline_run import evidence, ps, Plane, plate, source
from registered import performance
from raster import raster
from windows import frame
from inspection.chin_motion import Mandible, Support, travel
from inspection.records import checksum
from mouth103 import OUT, valid, write, CACHE, identity
from plates import label, BG, MINT, AMBER, MUTED, INK


def plate_pair(k, action, records, skull):
    side = 1 if k == "right" else -1
    record = records[k]
    pitch = float(record["pitch"])
    if not plate(skull, k, action):
        return None
    _, marks, _ = source(record["ref"])
    guess = marks[4]
    plane = Plane(guess + np.array([-side * 52, 56.0]) / pitch, pitch, (746, 800), 0.2)
    seed = plane.uv(guess)[1]
    obs = []
    receipt = []
    for name in ("neutral", action):
        rgb, warp, sha = plate(skull, k, name)
        obs.append(plane.photo(rgb, warp))
        receipt.append(dict(photo=sha, warp=warp.tolist()))
    return obs, side, plane, seed, receipt


def sample(masks, side, plane, seed):
    curves = [ps.boundary(m, side) for m in masks]
    table = {}
    for reach in (48.0, 52.0, 56.0):
        for window in (19.0, 21.0, 23.0):
            try:
                pair = [
                    Support.sample(x, plane.step, seed, reach=reach, window=window)
                    for x in curves
                ]
                table[f"{reach:g}/{window:g}"] = travel(*pair)
            except ValueError as e:
                table[f"{reach:g}/{window:g}"] = dict(failed=str(e))
    return table, curves


def panel(path, k, action, plane, side, tiles):
    w, h = 310, 306
    board = Image.new("RGB", (len(tiles) * (w + 5) + 19, h + 129), BG)
    g = ImageDraw.Draw(board)
    label(
        g,
        (10, 10),
        action.upper() + "     /     " + k + "      ·      Estimated chin movement",
        21,
        INK,
        True,
    )
    base = int(32 / plane.step)
    for i, (name, im, item, edges) in enumerate(tiles):
        ox = 10 + i * (w + 5)
        label(g, (ox, 44), name, 17, INK, True)
        im = im.copy()
        p = ImageDraw.Draw(im)
        for tag, color, edge in zip(("neutral", "active"), (AMBER, MINT), edges):
            spans = item.get(tag, [])
            if not spans:
                continue
            # The rightmost scan jumps to the neck below the chin. Never
            # join that silhouette discontinuity with a fictitious edge.
            last = None
            for j, x in enumerate(edge):
                if not np.isfinite(x) or j * plane.step < min(p[1] for p in spans) - 6:
                    last = None
                    continue
                if j * plane.step > max(p[1] for p in spans) + 1:
                    break
                pt = (x if side == 1 else im.width - 1 - x, j)
                if last is not None and abs(pt[0] - last[0]) * plane.step < 3:
                    p.line([last, pt], fill=color, width=3)
                last = pt
            for x, y in item.get(tag, []):
                x = x / plane.step if side == 1 else im.width - 1 - x / plane.step
                y = y / plane.step
                p.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
        crop = im.crop(
            (
                0 if side == -1 else im.width - 628,
                base,
                628 if side == -1 else im.width,
                base + 620,
            )
        )
        board.paste(crop.resize((w, h), Image.Resampling.LANCZOS), (ox, 68))
        readings = (
            "Insufficient"
            if "failed" in item
            else f"Forward {item['front']:+.1f}       Down {item['down']:+.1f}"
        )
        label(g, (ox, h + 76), readings, 16, MINT if i == 0 else INK, True)
    label(
        g,
        (10, h + 103),
        "Orange at rest      ·      Green in motion      ·      Nominal image-plane mm      ·      Same registration throughout",
        15,
        MUTED,
    )
    board.save(path, quality=97, subsampling=0)


def run(
    tag,
    master="slip2",
    level=1,
    actions=("aa", "smile", "ee", "bite", "labial"),
    setting="origin2",
    skull_tag="skullcheck3",
    shared="commonfix1",
):
    start = monotonic()
    info, cams, records, skull = evidence(setting, skull_tag, shared)
    out = OUT / valid(tag)
    out.mkdir()
    reports = {}
    for action, pose in performance(master, actions, level):
        indices = [np.unique(pose.tri[pose.part == i]) for i in [5, 6]]
        model = Mandible.from_rows(pose.neutral, pose.action, *indices)
        rigid = model.transport(pose.neutral)
        inc = indices[1]
        inc = inc[pose.neutral[inc, 2] > np.max(pose.neutral[inc, 2]) - 3.0]
        delta = (pose.action[inc] - pose.neutral[inc]).mean(0)
        rot = Rotation.from_matrix(model.rotation.T).as_rotvec() * 180 / np.pi
        rigid_stats = dict(
            rotation_deg=rot.tolist(),
            incisors=delta.tolist(),
            residual_mm=model.residual,
            upper_mm=model.upper_error,
        )
        for k in ("left", "right"):
            obs = plate_pair(k, action, records, skull)
            if obs is None:
                continue
            images, side, pl, seed, receipt = obs
            ref, edges = sample(images, side, pl, seed)
            central = "52/21"
            tiles = [("Reference", Image.fromarray(images[1]), ref[central], edges)]
            table = {"photo": ref}
            for mode, c in cams.items():
                lens = c[k]

                def show(v):
                    return raster(pl.clip(lens.project(v)), pose.tri, *pl.size)[0] >= 0

                rest = show(pose.neutral)
                for desc, vertices, title in (
                    ("live", pose.action, "Reopened sculpt"),
                    ("jaw", rigid, "Jaw prediction on rest shape"),
                ):
                    read, edges = sample([rest, show(vertices)], side, pl, seed)
                    table[desc + "/" + mode] = read
                    if mode == "recorded":
                        picture = frame(pl, lens, vertices, pose.tri, pose.part, -42)
                        tiles.append((title, picture, read[central], edges))
            key = action + "_" + k
            panel(out / (valid(key) + ".jpg"), k, action, pl, side, tiles)
            reports[key] = dict(rigid=rigid_stats, references=receipt, tests=table)
            print(
                key,
                [
                    [
                        name,
                        round(row[central]["front"], 2),
                        round(row[central]["down"], 2),
                        sum("failed" not in m for m in row.values()),
                    ]
                    for name, row in table.items()
                    if "failed" not in row[central]
                ],
                flush=True,
            )
    stats = dict(
        seconds=round(monotonic() - start, 2),
        reports=reports,
        master=identity(master),
        level=level,
        setting=checksum(CACHE / setting / "placement.json"),
        skull=checksum(CACHE / skull_tag / "pairs.json"),
    )
    write(out / "supports.json", stats)
    print(tag, stats["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--master", default="slip2")
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument(
        "--actions", nargs="+", default=["aa", "smile", "ee", "bite", "labial"]
    )
    run(**vars(cli.parse_args()))
