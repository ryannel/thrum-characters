"""Fuse masked calibrated facade photographs. Leave gaps unfilled and report their extent."""

from pathlib import Path
import argparse
import json
from time import perf_counter
import cv2
import numpy as np
from ...receipts import atomic_write_json, sha256_file
from .frames import candidates
from .survey import detect
from .bays import infer, mark
from .eaves import filtered


def register(config, root, ids=None, mask=True):
    height, span, ppm = map(float, (config["height"], config["length"], config["ppm"]))
    w, h = round(span * ppm), round(height * ppm)
    cuts = config["cuts_m"]
    if (
        len(cuts) < 2
        or cuts[0] != 0
        or abs(cuts[-1] - span) > 0.003
        or any(not 4 <= r - left <= 24 for left, r in zip(cuts, cuts[1:]))
        or not 16 <= ppm <= 256
        or not 0 < config["band"] < height
        or min(w, h) < 50
        or w * h > 20_000_000
    ):
        raise ValueError("Check metric cuts, shop band, limits and sampling rate")
    indices = list(range(len(config["views"]))) if ids is None else list(ids)
    if (
        not indices
        or len(set(indices)) != len(indices)
        or len(indices) > 128
        or any(i < 0 or i >= len(config["views"]) for i in indices)
    ):
        raise ValueError("Select 1–128 distinct photos")
    canvas = np.full((h, w, 3), 255, np.uint8)
    best = np.zeros((h, w), np.float32)
    count = np.zeros((h, w), np.uint8)
    frames = []
    seen = set()
    for i in indices:
        frame = config["views"][i]
        path = root / frame["file"]
        digest = sha256_file(path)
        if digest in seen or frame.get("sha256", digest) != digest:
            raise ValueError("Repeated photo or changed source")
        seen.add(digest)
        im = cv2.imread(str(path))
        if im is None:
            raise ValueError(f"Cannot decode {path}")
        ih, iw = im.shape[:2]
        ratio = iw / frame.get("annotated_width", iw)
        landmarks = np.array(frame["pairs"], np.float64)
        if (
            landmarks.ndim != 2
            or landmarks.shape[0] < 4
            or landmarks.shape[1] != 4
            or not np.isfinite(landmarks).all()
        ):
            raise ValueError("Supply at least four [u,v,x,z] controls")
        points = landmarks[:, :2] * ratio
        dest = landmarks[:, 2:] * [ppm, -ppm] + [-0.5, h - 0.5]
        H, _ = cv2.findHomography(points, dest)
        if H is None or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-10:
            raise ValueError("Singular facade calibration")
        err = cv2.perspectiveTransform(points[None, :, :], H)[0] - dest
        rms = float(np.linalg.norm(err) / np.sqrt(len(points)) / ppm)
        if rms > 0.18:
            raise ValueError(
                f"Control residual {rms:.2f} m exceeds the 18 cm review limit"
            )
        valid = np.full((ih, iw), 255, np.uint8)
        if mask:
            for poly in frame.get("exclude", []):
                cv2.fillPoly(
                    valid, [np.rint(np.array(poly) * ratio).astype(np.int32)], 0
                )
        valid = cv2.erode(valid, np.ones((5, 5), np.uint8))
        ok = cv2.warpPerspective(valid, H, (w, h)) == 255
        # The local area magnification of the inverse homography estimates
        # source resolution. Prefer well-resolved pixels away from the border.
        scale = np.linalg.inv(H)
        y, x = np.ogrid[:h, :w]
        q = scale[2, 0] * x + scale[2, 1] * y + scale[2, 2]
        native = (abs(np.linalg.det(scale)) / np.maximum(np.abs(q), 1e-5) ** 3) ** 0.5
        col = (np.arange(iw, dtype=np.float32) + 0.5) / iw - 0.5
        weight = cv2.warpPerspective(np.tile(1 - col**2, (ih, 1)), H, (w, h))
        score = (native * weight).astype(np.float32)
        use = ok & (score > best)
        warped = cv2.warpPerspective(im, H, (w, h))
        canvas[use] = warped[use]
        best[use] = score[use]
        count += ok
        frames.append(
            dict(
                index=i + 1,
                source=digest,
                valid_fraction=float(ok.mean()),
                rms_m=rms,
                controls=len(points),
                mask_count=len(frame.get("exclude", [])) if mask else 0,
                H=H.tolist(),
            )
        )
    return canvas, count, frames


def visible(count, box):
    x, y, w, h = box[:4]
    section = count[
        max(0, round(y - h * 0.5)) : round(y + h * 0.5),
        max(0, round(x - w * 0.5)) : round(x + w * 0.5),
    ]
    return float((section > 0).mean()) if section.size else 0.0


def observations(config, pixels, count):
    ppm = config["ppm"]
    h = len(pixels)
    band = round(h - ppm * config["band"])
    cuts = [round(x * ppm) for x in config["cuts_m"]]
    _, glass = detect(pixels, cuts, band, h, config["length"])
    frames = candidates(pixels, ppm)
    return dict(
        glass=[(x + w / 2, y + t / 2, w, t, 1.0) for x, y, w, t in glass],
        frames=[
            r for r in frames if r[1] + r[3] * 0.5 < band and h - r[1] < 12.58 * ppm
        ],
    )


def inspect(calibration, out, ids=None, mask=True, roof=True):
    start = perf_counter()
    config = json.loads(calibration.read_text())
    pixels, count, frames = register(config, calibration.parent, ids, mask)
    obs = observations(config, pixels, count)
    chosen, eaves = filtered(config, pixels, count, obs) if roof else (obs, None)
    prediction = infer(config, count, chosen)
    prediction["eaves"] = eaves
    elapsed = perf_counter() - start
    out.mkdir(exist_ok=True, parents=True)
    cv2.imwrite(str(out / "rectified.png"), pixels)
    cv2.imwrite(str(out / "coverage.png"), np.minimum(count, 3) * 80)
    cv2.imwrite(str(out / "survey.png"), mark(pixels, config, prediction))
    digest = sha256_file(calibration)
    prediction["calibration_sha256"] = digest
    prediction["views"] = [v["source"] for v in frames]
    atomic_write_json(out / "proposal.json", prediction)
    for name, rows in obs.items():
        draw = pixels.copy()
        for x, y, w, h, q in rows:
            v = visible(count, [x, y, w, h])
            cv2.rectangle(
                draw,
                (round(x - w / 2), round(y - h / 2)),
                (round(x + w / 2), round(y + h / 2)),
                (54, 219, 77) if v > 0.94 else (18, 154, 252),
                3,
            )
        cv2.imwrite(str(out / (name + ".png")), draw)
    stats = dict(
        seconds=round(elapsed, 3),
        coverage=float((count > 0).mean()),
        repeated=float((count > 1).mean()),
        views=frames,
        detectors=obs,
        calibration_sha256=digest,
        proposal_sha256=sha256_file(out / "proposal.json"),
    )
    atomic_write_json(out / "observations.json", stats)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("calibration", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ids", nargs="+", type=lambda s: int(s) - 1)
    p.add_argument("--no-mask", dest="mask", action="store_false")
    p.add_argument("--no-roof-check", dest="roof", action="store_false")
    r = inspect(**vars(p.parse_args()))
    print(r["seconds"], r["coverage"], {k: len(v) for k, v in r["detectors"].items()})
