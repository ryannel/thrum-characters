"""Cross-check profile calibration with visible pupils in unchanged cameras."""

from pathlib import Path
import argparse
from time import monotonic
from itertools import combinations
import numpy as np
from PIL import Image, ImageDraw
import cv2
from cache100 import verify, proof, valid
from archive101 import CACHE
from target import read, write, HOME, SUBJECT
from face_angles import recorded
from source_geometry import ORDER
from fixed_skull import anchors, points
from targets100 import source
from inspection.frame_evidence import through_fixed
import inspection.frame_evidence
from harness.side_lens import yaw
from profile_check import lenses, mouth_center
from registered import performance
from inspection.records import Record, contract, checksum
from inspection.pupil_anchor import probe, compare
import inspection.pupil_anchor
from inspection.view_conflict import Constellation
from inspection.projection import draw
from inspection.plane import Plane
from plates import label, clay, MINT, AMBER, INK, BG, MUTED
from raster import raster

STATES = ("neutral", "smile", "aa", "ee", "bite")
SIDES = ("left", "right")


def captures(skull):
    """Reuse the fixed upper-head support for both frames in a bearing."""
    counts = {}
    for field in ("live", "fixed"):
        ids = {}
        crops = {}
        for view in ORDER:
            base = skull["pairs"][view]["tests"]["neutral"]
            ids[view] = base[field]
            if not base["reliable"]:
                raise ValueError("Missing registration")
            region = anchors(base["live"])[0]
            if field == "fixed":
                region = cv2.warpAffine(
                    region.astype("B"),
                    np.asarray(base["matrix"]),
                    region.shape[::-1],
                    flags=cv2.INTER_NEAREST,
                ).astype(bool)
            crops[view] = region
        result = {}
        for a, b in combinations(ORDER, 2):
            u, v = points(ids[a]).mutual(points(ids[b]))
            ok = (
                crops[a][tuple(u.astype(int)[:, ::-1].T)]
                & crops[b][tuple(v.astype(int)[:, ::-1].T)]
            )
            result[a + "_" + b] = dict(n=len(u), upper=int(ok.sum()))
        counts["smile" if field == "fixed" else "neutral"] = result
    return counts


def plate(skull, view, act):
    tests = skull["pairs"][view]["tests"]
    parent = tests["neutral"]
    if act == "neutral":
        key = parent["live"]
        sha = parent["live_sha"]
        warp = np.eye(2, 3)
    else:
        key = parent["fixed"]
        sha = parent["fixed_sha"]
        if not parent["reliable"]:
            return
        to_fixed = np.eye(2, 3)
        if act != "smile":
            other = tests.get(act)
            if other is None or not other["reliable"]:
                return
            if other["fixed_sha"] != sha:
                raise ValueError("Check common smile")
            to_fixed = np.asarray(other["matrix"])
            key = other["live"]
            sha = other["live_sha"]
        warp = through_fixed(to_fixed, parent["matrix"])
    if verify(key)["sha"] != sha:
        raise ValueError("Stale exposure")
    return np.array(proof(key)), warp, sha


def inspect(s, cam, pose, p):
    im = draw(cam, s, p, pose.tri, pose.part)
    coords = s.clip(cam.project(p))
    eye = (pose.part >= 2) & (pose.part <= 4)
    globe = raster(coords, pose.tri[eye], *s.size)[0] >= 0
    return im, globe


def predict(measured, cameras, records):
    """Triangulate the two putative pupil centres without either profile."""
    obs = {}
    for key, entry in measured.items():
        if entry["status"] != "supported":
            continue
        view, side = key.split("_")
        if view not in SIDES:
            obs.setdefault(view, {})[side] = entry["registered"]
    result = {}
    for side in ("R", "L"):
        subset = {v: {side: r[side]} for v, r in obs.items() if side in r}
        if len(subset) < 3:
            continue
        rays = Constellation(
            cameras["recorded"], subset, mouth_center(records) + [0, 60, -15]
        )
        xyz, ok = rays.position(side)
        if not ok:
            continue
        view = "left" if side == "L" else "right"
        r = measured.get(view + "_" + side)
        if not r or r["status"] != "supported":
            continue
        projected = {
            tag: (bank[view].project(xyz)[:2] - r["registered"]).tolist()
            for tag, bank in cameras.items()
        }
        result[side] = dict(
            trained=list(subset),
            point=xyz.tolist(),
            errors_px=projected,
            train_px={
                k: (cameras["recorded"][k].project(xyz)[:2] - m[side]).tolist()
                for k, m in subset.items()
            },
        )
    return result


def display(out, act, rows, labels):
    width = 305
    height = 245

    def panel(lines, headings, dest):
        if not lines:
            return
        tile = Image.new(
            "RGB", (len(headings) * width + 14, 58 + height * len(lines)), BG
        )
        b = ImageDraw.Draw(tile)
        for i, heading in enumerate(headings):
            label(b, (11 + i * width, 9), heading, 19, INK, True)
        for j, cells in enumerate(lines):
            y = 49 + j * height
            for i, cell in enumerate(cells):
                if cell is None:
                    continue
                rgb, t, pt, ref = cell
                x = 11 + i * width
                ratio = 294 / rgb.width
                rgb = rgb.resize(
                    (294, round(rgb.height * ratio)), Image.Resampling.LANCZOS
                )
                if pt is not None:
                    cx, cy = (np.array(pt) + 0.5) * ratio - 0.5
                    d = ImageDraw.Draw(rgb)
                    for radius, col in [(17, BG), (16, MINT if ref else AMBER)]:
                        d.ellipse(
                            (cx - radius, cy - radius, cx + radius, cy + radius),
                            outline=col,
                            width=2,
                        )
                tile.paste(rgb, (x, y + 30))
                label(b, (x, y), t, 16, AMBER if "hidden" in t else MUTED)
        tile.save(out / (act + dest + ".jpg"), quality=97, subsampling=0)

    full = {}
    profile = []
    for key, cells in rows:
        view, side = key.split("_")
        cells = [(*cell, j == 0) for j, cell in enumerate(cells)]
        if view in SIDES:
            profile.append(cells)
        else:
            full.setdefault(view, {})[side] = cells
    panel(profile, labels, "_profiles")
    panel(
        [row.get("R", [None] * 2) + row.get("L", [None] * 2) for row in full.values()],
        [labels[0], labels[1] + "   ·   R", labels[0], labels[1] + "   ·   L"],
        "",
    )


def run(
    tag,
    master="teeth2",
    skull="skullcheck3",
    level=1,
    trials=("precam2", "fixedcam1", "postcam2"),
):
    tick = monotonic()
    path = CACHE / valid(skull) / "pairs.json"
    db = read(path)
    records = valid(db["records"])
    spec, _, cams = recorded(records)
    if db["cameras"] != checksum(HOME / records / "cameras.json"):
        raise ValueError("Stale calibration")
    files = {"recorded": db["cameras"]}
    views = {"recorded": cams}
    for t in trials:
        views[t] = cams | lenses(t, records)
        files[t] = checksum(CACHE / t / "trial.json")
    out = CACHE / valid(tag)
    out.mkdir()
    raw = captures(db)
    print(
        "Maximum upper matches",
        {k: max(v["upper"] for v in d.values()) for k, d in raw.items()},
        flush=True,
    )
    pupil = {v: source(spec["records"][v]["rest"])[1] for v in ORDER}
    observations = {}
    checks = {}
    asset = checksum(HOME / valid(master) / SUBJECT.blend)
    rules = contract(
        [
            Path(__file__),
            Path(inspection.pupil_anchor.__file__),
            Path(inspection.frame_evidence.__file__),
        ]
    )
    log = Record(
        SUBJECT.blend.split(".")[0].lower(),
        master + "_l" + str(level),
        asset,
        "fit",
        "pupil",
        rules,
    )
    for gesture, pose in performance(master, STATES[1:], level):
        if pose.sha != asset:
            raise ValueError("Stale build")
        for act in (["neutral", gesture] if gesture == "smile" else [gesture]):
            rows = []
            info = {}
            for view in ORDER:
                record = spec["records"][view]
                if record["photo"] != db["pairs"][view]["tests"]["neutral"]["live_sha"]:
                    raise ValueError("Different source")
                entry = plate(db, view, act)
                if entry is None:
                    continue
                pic, warp, sha = entry
                for mark, side in ((468, "R"), (473, "L")):
                    if (view, side) in (("left", "R"), ("right", "L")):
                        continue
                    s = Plane(pupil[view][mark], record["pitch"], (276, 184), 0.101)
                    rgb = s.photo(pic, warp)
                    claim = probe(rgb, s.step)
                    rec = dict(claim, source=sha, renders={})
                    if "xy" in claim:
                        delta = (
                            np.array(claim["xy"]) - 0.5 * (np.array(s.size) - 1)
                        ) * s.step
                        rec["registered"] = (delta / s.pitch + s.center).tolist()
                        rec["landmark_error"] = float(np.linalg.norm(delta))
                    key = view + "_" + side
                    cells = [
                        (
                            Image.fromarray(rgb),
                            view + " " + side + "    /    " + claim["status"],
                            claim.get("xy"),
                        )
                    ]
                    event = log.case(
                        act,
                        key,
                        [sha, files, checksum(path), s.center.tolist()],
                        plate=act + ("_profiles" if view in SIDES else "") + ".jpg",
                    )
                    for name, bank in views.items():
                        if name != "recorded" and view not in SIDES:
                            continue
                        c = bank[view]
                        im, globe = inspect(
                            s,
                            c,
                            pose,
                            pose.neutral if act == "neutral" else pose.action,
                        )
                        result = compare(claim, im.part, globe, s.step)
                        rec["renders"][name] = result
                        active = result["status"] != "insufficient"
                        visible = result["status"] == "visible"
                        log.add(
                            event,
                            name,
                            "no_pupil",
                            "weak" if not active else "check" if visible else "failed",
                            "flag",
                            error=int(not visible) if active else None,
                            coverage=int(active),
                            details=result,
                        )
                        log.add(
                            event,
                            name,
                            "centre",
                            "check" if visible else "insufficient",
                            "mm",
                            error=result.get("error"),
                            coverage=int(visible),
                            tolerance=0.1,
                            details=result,
                        )
                        for field in ("to_globe", "to_eye", "to_pupil"):
                            v = result.get(field)
                            log.add(
                                event,
                                name,
                                field,
                                "check" if v is not None else "insufficient",
                                "mm",
                                error=v,
                                coverage=int(v is not None),
                                tolerance=0.1,
                                details=result,
                            )
                        text = f"{abs(yaw(c)):.1f}°    /    " + (
                            f'{result["error"]:.2f} mm' if visible else result["status"]
                        )
                        cells.append(
                            (
                                clay(im, s.step, light=43 if view == "right" else -43),
                                text,
                                result.get("xy"),
                            )
                        )
                    info[key] = rec
                    rows.append((key, cells))
                    if view in SIDES:
                        print(
                            act,
                            key,
                            claim["status"],
                            [
                                round(v["error"], 2) if "error" in v else v["status"]
                                for v in rec["renders"].values()
                            ],
                        )
            observations[act] = info
            checks[act] = predict(info, views, records)
            display(out, act, rows, ["Photo    /    " + act, "Recorded", *trials])
    write(
        out / "eye.json",
        dict(
            version=1,
            asset=asset,
            source=checksum(path),
            cameras=files,
            observations=observations,
            held=checks,
            texture=raw,
            seconds=round(monotonic() - tick, 2),
        ),
    )
    log.save(out, receipt=checksum(out / "eye.json"))
    print("Elapsed", round(monotonic() - tick, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--master", default="teeth2")
    cli.add_argument("--skull", default="skullcheck3")
    cli.add_argument("--level", type=int, default=1)
    run(**vars(cli.parse_args()))
