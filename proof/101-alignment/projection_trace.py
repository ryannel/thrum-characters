"""What appears at each measured tooth in the registered image?"""

import argparse
from time import monotonic
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import cv2
from archive101 import CACHE
from target import read, write, HOME, SUBJECT
from cache100 import valid
from source_geometry import ACTS, ORDER
from profile_check import adjusted, lenses
from tooth_address import readings, fingerprint
from registered import performance
from inspection.records import Record, contract, checksum
from inspection.projection_audit import Layers, rates
import inspection.projection_audit
from inspection.crown_address import name
from harness.side_lens import yaw
from windows import frame
from plates import label, font, INK, MINT, MUTED, BG, AMBER


def marked(base, labels, reference):
    panel = base.resize((1200, 800), Image.Resampling.LANCZOS)
    pen = ImageDraw.Draw(panel)
    sites = []
    for k, m in labels.items():
        yy, xx = np.where(m)
        if len(yy) < 36:
            continue
        color = MINT if reference else AMBER
        for c in cv2.findContours(
            m.astype("B"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )[0]:
            coords = (c.reshape(-1, 2) * 2 + 0.5).ravel().tolist()
            if len(coords) > 2:
                pen.line(coords, fill=color, width=3)
        centr = np.median(np.column_stack([xx, yy]), axis=0)
        x, y = np.rint(centr * 2 + 0.5).astype(int)
        sites.append((x, y, k, color))
    # Keep narrow, overlapping central incisors legible.
    previous = []
    for x, y, k, color in sorted(sites):
        Y = next(
            (
                y + d
                for d in (0, -39, 39, -78, 78, -117, 117)
                if all(abs(x - u) > 50 or abs(y + d - v) > 36 for u, v in previous)
            ),
            None,
        )
        if Y is None:
            continue
        previous.append((x, Y))
        if Y != y:
            pen.line((x, y, x, Y), fill=color, width=3)
            pen.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color, outline=BG)
        pen.rounded_rectangle((x - 23, Y - 16, x + 23, Y + 16), radius=6, fill=BG)
        pen.text((x, Y), name(k)[1:], fill=color, font=font(21, True), anchor="mm")
    return panel


def sheet(path, shot, g, states, views):
    count = len(views) + 1
    im = Image.new("RGB", (count * 526 + 12, 664), BG)
    b = ImageDraw.Draw(im)
    v, u = np.where(g["opening"].likely)
    x, y = (
        np.rint(np.clip([np.median(u), np.median(v)], [212, 101], [388, 299])).astype(
            int
        )
        * 2
    )
    for i, rec in enumerate([None, *views]):
        left = 12 + i * 526
        if not i:
            title = "Photograph   /   " + shot.action + " " + shot.bearing
            picture = Image.fromarray(shot.rgb)
            lab = states
        else:
            title, picture, visible, score = rec
            lab = {k: visible == k for k in np.unique(visible) if k != 0}
        label(b, (left, 10), title, 21, INK, True)
        displays = [
            picture.resize((1200, 800), Image.Resampling.LANCZOS),
            marked(picture, lab, i == 0),
        ]
        for n, tile in enumerate(displays):
            im.paste(
                tile.crop((x - 424, y - 198, x + 424, y + 198)).resize(
                    (514, 240), Image.Resampling.LANCZOS
                ),
                (left, 54 + 246 * n),
            )
        if not i:
            label(b, (left, 558), "Order counted from the front", 19, MINT, True)
            label(
                b, (left, 591), "The first visible tooth can be ambiguous.", 16, MUTED
            )
            label(
                b,
                (left, 621),
                "R and L refer to the subject. 1 is the central incisor.",
                16,
                MUTED,
            )
        else:
            label(
                b, (left, 558), "Actual rig slots    /    upper teeth", 19, AMBER, True
            )
            label(
                b,
                (left, 591),
                f'Any upper tooth   {score["visible_any"]:.1f}%      Same number   {score["visible_fixed"]:.1f}%',
                16,
                INK,
            )
            label(
                b,
                (left, 621),
                f'Best possible with labels alone   {score["visible_ordered"]:.1f}%',
                16,
                INK,
            )
    im.save(path, quality=96, subsampling=0)


def record(log, case, r, a, prefix):
    for k, v in rates(r).items():
        log.add(
            case,
            prefix + "_upper_teeth",
            k,
            "check",
            "% missed",
            error=100 - v,
            tolerance=0.5,
            details=dict(
                matched=v,
                tested_pixels=r["n"],
                excluded=r["overlap"],
                yaw=a,
                observed=a,
                mesh=r["n"],
            ),
        )
    for j, d in r["by_rank"].items():
        n = d["n"]
        for metric, count in d["parts"].items():
            value = n - count if metric == "matched" else count
            channel = "total_miss" if metric == "matched" else metric
            log.add(
                case,
                prefix + "_" + name(j),
                channel,
                "check" if n else "weak",
                "%",
                error=value / n * 100 if n else None,
                coverage=int(n > 0),
                tolerance=0.5,
                details=dict(d, yaw=a, observed=a, mesh=n),
            )


def run(
    tag,
    masters=("vd8a", "bound1", "seatclean2", "rimclean1", "teeth2"),
    network="sourcegeo1",
    trials=("precam2", "fixedcam1", "postcam2"),
    level=1,
):
    if (
        level not in (0, 1, 2)
        or not masters
        or not trials
        or len(set(trials)) != len(trials)
    ):
        raise ValueError("Check projection experiment")
    path = CACHE / valid(network) / "network.json"
    net = read(path)
    if net["source"] != checksum(CACHE / valid(net["capture"]) / "capture.json"):
        raise ValueError("Changed capture")
    cfg, _, src = readings(net["capture"])
    records = net["records"]
    if cfg["split"] != "fit" or net["outcomes"]["recorded"]["camera"] != checksum(
        HOME / valid(records) / "cameras.json"
    ):
        raise ValueError("Wrong lens")
    cams = {"recorded": {}}
    files = {"recorded": net["outcomes"]["recorded"]["camera"]}
    for key in trials:
        cams[key] = lenses(key, records)
        files[key] = checksum(CACHE / key / "trial.json")
    root = CACHE / valid(tag)
    root.mkdir()
    actors = {cfg["cases"][k]["info"]["actor"] for k in src}
    if len(actors) != 1:
        raise ValueError("Mixed actors")
    actor = actors.pop()
    rules = contract([Path(__file__), Path(inspection.projection_audit.__file__)])
    for master in masters:
        tick = monotonic()
        out = CACHE / valid(tag + "_" + master)
        out.mkdir()
        sha = checksum(HOME / valid(master) / SUBJECT.blend)
        log = Record(actor, master + "_l" + str(level), sha, "fit", "projection", rules)
        data = {}
        for act, pose in performance(master, ACTS, level):
            if pose.sha != sha:
                raise ValueError("Stale master")
            for v in ORDER:
                key = act + "_" + v
                if key not in net["photos"]:
                    continue
                photo = net["photos"][key]
                s, g, m = src[key]
                if (
                    photo["stamp"] != fingerprint(m)
                    or s.split != "fit"
                    or photo["source"] != s.source
                ):
                    raise ValueError("Unknown observation")
                ordinals = {
                    int(a): int(i) for i, a in photo["ordinal"].items() if abs(a) <= 4
                }
                if not ordinals:
                    raise ValueError("Missing regions")
                states = {a: m[i].core for a, i in ordinals.items()}
                data[key] = results = {}
                title = key + ".jpg"
                viewlist = []
                pair = log.case(
                    act,
                    v,
                    [photo, files, level],
                    plate=title,
                    **(dict(detail=key + "_sensitivity.jpg") if s.profile else {}),
                )
                for label_name, trial in cams.items():
                    if label_name != "recorded" and not s.profile:
                        continue
                    shot = adjusted(s, trial, records)
                    maps = Layers.render(shot, pose, states)
                    r = maps.audit(states)
                    baseline = rates(r)
                    region_sets = {}
                    for attr in ("likely", "possible"):
                        receipt = maps.audit(
                            {a: getattr(m[i], attr) for a, i in ordinals.items()}
                        )
                        region_sets[attr] = dict(
                            rates=rates(receipt),
                            overlap=receipt["overlap"],
                            n=receipt["n"],
                        )
                    angle = float(yaw(shot.camera))
                    results[label_name] = dict(
                        rates=baseline,
                        camera=files[label_name],
                        yaw=angle,
                        rays=r,
                        regions=region_sets,
                    )
                    record(log, pair, r, angle, label_name)
                    display = label_name if label_name != "recorded" else "Recorded"
                    if label_name == trials[0]:
                        display = "Trial"
                    pic = frame(
                        s.plane,
                        shot.camera,
                        pose.action,
                        pose.tri,
                        pose.part,
                        -42 if v not in ("right", "low") else 42,
                    )
                    viewlist.append(
                        (
                            display + f"   /   {abs(angle):.1f}° yaw",
                            pic,
                            maps.visible,
                            baseline,
                        )
                    )
                sheet(out / title, s, g, states, viewlist[:2])
                if s.profile:
                    sheet(out / (key + "_sensitivity.jpg"), s, g, states, viewlist[1:])
                print(
                    master,
                    key,
                    [round(v, 1) for v in results["recorded"]["rates"].values()],
                    flush=True,
                )
        write(
            out / "layers.json",
            dict(
                version=1,
                master=sha,
                level=level,
                network=checksum(path),
                samples=data,
                seconds=round(monotonic() - tick, 2),
            ),
        )
        log.save(
            out,
            network=network,
            cameras=files,
            measurements=checksum(out / "layers.json"),
        )
        print(master, "elapsed", round(monotonic() - tick, 2), flush=True)
    write(
        root / "index.json",
        dict(
            network=network,
            masters=masters,
            cameras=files,
            measurements={
                k: checksum(CACHE / (tag + "_" + k) / "layers.json") for k in masters
            },
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--network", default="sourcegeo1")
    cli.add_argument(
        "--masters",
        nargs="+",
        default=["vd8a", "bound1", "seatclean2", "rimclean1", "teeth2"],
    )
    cli.add_argument(
        "--trials", nargs="+", default=["precam2", "fixedcam1", "postcam2"]
    )
    cli.add_argument("--level", type=int, default=1)
    run(**vars(cli.parse_args()))
