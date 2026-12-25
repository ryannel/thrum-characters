"""Cross-check the optical clip, gaze matrices and all five motion levels."""

from time import monotonic
from itertools import product
import argparse
import cv2
import numpy as np
from source105 import IMG, OUT, read, valid, write, checksum
from target import HOME, SUBJECT
from gaze_matrix import AIMS, EXTREME, LEVELS
from passage import sequence, FPS


def match(path, version):
    if (
        checksum(path / SUBJECT.blend) != version["sha"]
        or read(path / "master.json")["sha256"] != version["sha"]
    ):
        raise ValueError("Check saved rig")
    steps = list(sequence(read(path / "recipes.json")["actions"]))
    rows = version["frames"]
    if len(steps) != 130 or len(rows) != len(steps):
        raise ValueError("Partial take")
    for j, (r, (name, _, controls)) in enumerate(zip(rows, steps, strict=True)):
        if r["controls"] != controls or r["pose"] != name or r["frame"] != j:
            raise ValueError("Different performance")
    return rows


def decoded(path):
    doc = read(path / "clip.json")
    if (
        len(doc["versions"]) != 2
        or doc["rendered"] != 130
        or doc["hop"] != 1
        or doc["fps"] != FPS
    ):
        raise ValueError("Check encoded pair")
    a, b = doc["versions"]
    x = match(HOME / valid(a["master"]), a)
    y = match(HOME / valid(b["master"]), b)
    movie = path / "cornea.mp4"
    vid = cv2.VideoCapture(str(movie))
    px = doc["pixels"]
    h = round(px * 0.62)
    worst = 0.0
    drift = 0.0
    try:
        if not vid.isOpened() or abs(vid.get(cv2.CAP_PROP_FPS) - FPS) > 1.0e-4:
            raise ValueError("Check timing")
        for r, s in zip(x, y, strict=True):
            if any(
                r[k] != s[k]
                for k in ("pose", "frame", "controls", "yaw", "pitch", "theta")
            ):
                raise ValueError("Unmatched frames")
            if set(s["errors"]) != {"Left", "Right"} or not all(
                0 <= q < 0.002 for q in s["errors"].values()
            ):
                raise ValueError("Check chamber attachments")
            drift = max(drift, max(s["errors"].values()))
            ok, image = vid.read()
            if not ok or image.shape != (h + 88 + h % 2, 2 * px + 32, 3):
                raise ValueError("Incomplete clip")
            for j, item in enumerate([r, s]):
                src = path / (valid((a, b)[j]["master"]) + f"{item['frame']:03}.png")
                if item["file"] != src.name or checksum(src) != item["image"]:
                    raise ValueError("Check source frame")
                original = cv2.imread(str(src))
                col = 10 + j * (px + 12)
                err = float(
                    cv2.absdiff(image[44 : 44 + h, col : col + px], original).mean()
                )
                if err >= 3.0:
                    raise ValueError("Decode differs from render")
                worst = max(worst, err)
        if vid.read()[0]:
            raise ValueError("Trailing frames")
    finally:
        vid.release()
    return (
        y,
        b["master"],
        dict(
            file=checksum(movie),
            ledger=checksum(path / "clip.json"),
            frames=len(y),
            peak_mean_byte_error=worst,
            peak_attachment_error_mm=drift,
        ),
    )


def matrix(gaze, key, file, recipe, actions):
    rows = []
    for level, ext in product(range(3), (False, True)):
        path = IMG / valid(gaze + str(level + 4 * ext)) / "gaze.json"
        doc = read(path)
        if (
            doc["master"] != key
            or doc["file"] != file
            or doc["recipe"] != recipe
            or doc["level"] != level
            or doc["extreme"] != ext
        ):
            raise ValueError("Different rig or pose grid")
        samples = doc["rows"]
        pairs = set(
            product(
                actions,
                EXTREME if ext else AIMS,
                (0.0, 0.5, 0.9, 0.98, 1.0) if ext else LEVELS,
            )
        )
        keys = {(r["action"], tuple(r["theta"]), r["fraction"]) for r in samples}
        if pairs != keys or len(keys) != len(samples):
            raise ValueError("Missing or repeated pose")
        failed = []
        max_seal = 0.0
        for j, r in enumerate(samples):
            if r["fraction"] == 1.0:
                data = r["aperture"] + r["live_aperture"]
                if len(data) != 4:
                    raise ValueError("Missing eyelid reading")
                leak = max(w["area"] for w in data)
                if (leak > 0.12) != r["seal_leak"]:
                    raise ValueError("Incorrect closure flag")
                max_seal = max(max_seal, leak)
            if (
                r["contacts"]
                or r["live_contacts"]
                or r["seal_leak"]
                or not 0 <= r["rigid_mm"] <= 0.002
            ):
                failed.append(j)
        if failed != doc["failures"]:
            raise ValueError("Check contact data")
        rows.append(
            dict(
                level=level,
                extreme=ext,
                pin=checksum(path),
                count=len(samples),
                failures=failed,
                seal=max_seal,
                rigid=max(i["rigid_mm"] for i in samples),
                seconds=doc["seconds"],
            )
        )
    return rows


def intervals(path, frames, key, sha, recipe):
    src = path / "intervals.json"
    d = read(src)
    if (
        d["master"] != key
        or d["sha"] != sha
        or d["recipe"] != recipe
        or d["start"] != 0
        or d["stop"] != len(frames)
        or d["total"] != len(frames)
        or d["fps"] != FPS
        or set(d["levels"]) != {str(i) for i in range(5)}
    ):
        raise ValueError("Partial interval or changed file")
    failures = []
    pins = {}
    for level, original in d["levels"].items():
        file = path / ("level" + level + ".json")
        pins[level] = checksum(file)
        rows = read(file)
        counts = dict(fixed=0, live=0, interval=0)
        for i, (r, actual) in enumerate(zip(frames, rows["frames"], strict=True)):
            if (
                actual["frame"] != i
                or actual["action"] != r["pose"]
                or actual["weights"] != r["controls"]
            ):
                raise ValueError("Different motion")
            if set(actual["paths"]) != (set(counts) if i else {"fixed", "live"}):
                raise ValueError("Missing path test")
            for name, data in actual["paths"].items():
                if data["count"] > 0:
                    counts[name] += 1
                    failures.append(
                        dict(level=int(level), test=name, index=i, result=data)
                    )
        if counts != original or counts != rows["failed"]:
            raise ValueError("Inconsistent totals")
    return dict(
        pins=pins,
        source=checksum(src),
        frames=len(frames) * 5,
        swept=(len(frames) - 1) * 5,
        failures=failures,
        seconds=d["seconds"],
    )


def run(tag, clip="eyeclip1", gaze="polegaze", sweep="clear105a", gate=False):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    frames, key, film = decoded(OUT / valid(clip))
    file = checksum(HOME / key / SUBJECT.blend)
    rec = HOME / key / "recipes.json"
    actions = ["rest"] + [
        k
        for k, v in read(rec)["actions"].items()
        if v["controls"].get("Detail " + k.title(), 0.0) == 1.0
    ]
    checks = matrix(gaze, key, file, checksum(rec), actions)
    review = intervals(IMG / valid(sweep), frames, key, file, checksum(rec))
    clean = not review["failures"] and not any(t["failures"] for t in checks)
    write(
        out / "audit.json",
        dict(
            master=key,
            file=file,
            movie=film,
            gaze=checks,
            intervals=review,
            clear=clean,
            seconds=round(monotonic() - tick, 2),
        ),
    )
    print(
        key,
        "clean",
        clean,
        film,
        sum(t["count"] for t in checks),
        len(review["failures"]),
        round(monotonic() - tick, 2),
    )
    if gate and not clean:
        raise SystemExit(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--clip", default="eyeclip1")
    cli.add_argument("--gaze", default="polegaze")
    cli.add_argument("--sweep", default="clear105a")
    cli.add_argument("--gate", action="store_true")
    run(**vars(cli.parse_args()))
