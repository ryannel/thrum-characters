"""Freeze tooth IDs against one prior. Candidate geometry is never re-labelled."""

import argparse
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
import cv2
from archive101 import ROOT, CACHE, read, valid, FIT, VALIDATE
from target import write
from cast101 import sources
from registered import performance
from tooth_capture import images, ACTIONS
from inspection.records import checksum, signature
from inspection.tooth_instances import decode
from inspection.crown_address import name, anchored, screen, identify, corroborate
from inspection.oral_checks import challenge
from inspection.visibility import dice
from plates import label, BG, MUTED, INK, AMBER, MINT


def legacy(actor, rgb, masks):
    if actor not in FIT + VALIDATE:
        raise ValueError("Check legacy split")
    fixed = anchored(masks)
    h, w = rgb.shape[:2]
    region = ROOT / f"sources/{actor}/mouth-mask.png"
    with Image.open(region) as f:
        colors = np.array(f.convert("RGB").resize((w, h), Image.Resampling.NEAREST))
    lab = (colors > 128).astype("B") @ np.uint8([1, 2, 4])
    _, x = np.where(lab == 1)
    cx = round(np.median(x))
    radius = max(1, int(np.diff(np.percentile(x, [1, 99]))[0] * 0.118))
    seam = cx - radius + np.argmin((lab[:, cx - radius : cx + radius + 1] == 1).sum(0))
    truth = {
        s * j: (lab == k) & (s * (np.arange(w) - seam) >= 0)
        for s in [-1, 1]
        for j, k in enumerate([1, 2, 4], 1)
    }
    metric = {name(k): dice(masks[i].likely, truth[k]) for k, i in fixed.items()}
    return dict(
        label=checksum(region), teeth=metric, mean=np.mean(list(metric.values())).item()
    )


def readings(directory):
    path = CACHE / valid(directory)
    cfg = read(path / "capture.json")
    masks = {}
    bench = {}
    frames = {
        s.action + "_" + s.bearing: s
        for s in sources(ACTIONS, cfg["records"], reserve=cfg["split"] == "reserved")
    }
    for case, rgb, g, step, row in images(cfg["records"], cfg["source"], cfg["split"]):
        entry = cfg["cases"][case]
        if entry["info"] != row or entry["step"] != step:
            raise ValueError("Different capture")
        parts = decode(path, entry, rgb, g)
        if g is None:
            bench[case] = legacy(case, rgb, parts)
        else:
            masks[case] = (frames[case], g, parts)
    if masks.keys() != frames.keys():
        raise ValueError("Missing frames")
    return cfg, bench, masks


def fingerprint(parts):
    return signature(
        [
            [
                r.arch,
                signature(
                    np.packbits(np.stack([r.core, r.likely, r.possible])).tolist()
                ),
            ]
            for r in parts
        ]
    )


def annotate(pic, items):
    for i, mask, ok in items:
        if not mask.any():
            continue
        y, x = np.nonzero(mask)
        c = (146 + 104 * np.cos(np.arange(3) * 2.1 + (i % 17) * 1.71)).astype("B")
        if ok:
            pic[mask] = 0.35 * pic[mask] + 0.65 * c
        cv2.drawContours(
            pic,
            cv2.findContours(
                mask.astype("B"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )[0],
            -1,
            (225, 236, 255) if ok else (251, 126, 60),
            1,
        )
        if len(y) < 150:
            continue
        p = tuple(int(v) for v in [x.mean() - 11, y.mean() + 5])
        cv2.putText(
            pic,
            name(i) if ok else "?",
            p,
            cv2.FONT_HERSHEY_DUPLEX,
            0.48,
            (20, 26, 34),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            pic,
            name(i) if ok else "?",
            p,
            cv2.FONT_HERSHEY_DUPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def freeze(master, label_out, capture):
    start = monotonic()
    out = CACHE / valid(label_out)
    if out.exists():
        raise FileExistsError(label_out)
    cfg, bench, masks = readings(capture)
    for k, b in bench.items():
        print(k, round(b["mean"], 4))
    panels = {}
    stamps = {}
    for k, pose in performance(master, ACTIONS, 1):
        for case, (shot, g, parts) in masks.items():
            if k != shot.action:
                continue
            visible = screen(shot, pose)
            projected = screen(shot, pose, "crowns")
            ids = identify(parts, projected, visible, shot.plane.step, shot.profile)
            conflict = challenge(
                shot.rgb, shot.plane.step, g["opening"].possible, g["enamel"].likely
            )
            if conflict.status == "failed":
                for m in ids:
                    m["disputed"].append("chroma")
            panels[case] = visible
            stamps[case] = dict(
                action=k,
                bearing=shot.bearing,
                source=shot.source,
                assignments=ids,
                count=len(parts),
                chroma=conflict.status,
                stamp=fingerprint(parts),
            )
    support = corroborate(stamps.values())
    out.mkdir()
    n = 0
    for key in ACTIONS:
        group = [case for case, s in stamps.items() if s["action"] == key]
        if not group:
            continue
        frame = Image.new("RGB", (1216, 236 * len(group) + 46), BG)
        d = ImageDraw.Draw(frame)
        label(d, (12, 10), "Photo    /    Ambiguous in orange", 21, INK, True)
        label(d, (614, 10), "Prior    /    Visible crowns", 21, INK, True)
        for i, case in enumerate(group):
            shot, g, parts = masks[case]
            visible = panels[case]
            pairs = {
                r["index"]: r["number"]
                for r in stamps[case]["assignments"]
                if not r["disputed"]
            }
            print(
                case, len(parts), len(pairs), [name(k) for k in sorted(pairs.values())]
            )
            n += len(pairs)
            a = shot.rgb.copy()
            b = a.copy()
            annotate(
                a,
                [(pairs.get(j, 0), r.likely, j in pairs) for j, r in enumerate(parts)],
            )
            annotate(
                b,
                [
                    (v, visible == v, True)
                    for v in np.setdiff1d(np.unique(visible), [0])
                    if np.sum(visible == v) > 85
                ],
            )
            mid = np.nonzero(g["opening"].likely)[0]
            y = int(np.clip(np.median(mid) - 100, 0, 200)) if len(mid) else 100
            frame.paste(
                Image.fromarray(np.hstack([a[y : y + 200], b[y : y + 200]])),
                (8, 46 + i * 236),
            )
            label(d, (12, 248 + 236 * i), case, 19, MINT)
        frame.save(out / (key + ".jpg"), quality=96, subsampling=0)
    sec = round(monotonic() - start, 2)
    write(
        out / "slots.json",
        dict(
            version=1,
            prior=master,
            prior_sha=pose.sha,
            capture=capture,
            source=checksum(CACHE / capture / "capture.json"),
            split=cfg["split"],
            records=cfg["records"],
            legacy=bench,
            frames=stamps,
            support=support,
            used=n,
            seconds=sec,
        ),
    )
    print(label_out, n, "accepted of", sum(s["count"] for s in stamps.values()), sec)


def locked(label_in):
    row = read(CACHE / valid(label_in) / "slots.json")
    if (
        row["source"] != checksum(CACHE / valid(row["capture"]) / "capture.json")
        or row["version"] != 1
    ):
        raise ValueError("Check slot recipe")
    cfg, _, masks = readings(row["capture"])
    if (
        cfg["split"] != row["split"]
        or row["records"] != cfg["records"]
        or masks.keys() != row["frames"].keys()
    ):
        raise ValueError("Check input set")
    cases = {}
    for case, entry in row["frames"].items():
        shot, g, parts = masks[case]
        if fingerprint(parts) != entry["stamp"] or shot.source != entry["source"]:
            raise ValueError("Patch set changed")
        ids = {
            m["number"]: parts[m["index"]]
            for m in entry["assignments"]
            if not m["disputed"]
        }
        cases[case] = (shot, g, ids, entry)
    return row, cases


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label_out")
    cli.add_argument("--capture", default="crowncache1")
    freeze(**vars(cli.parse_args()))
