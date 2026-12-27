"""Measure one street from a photograph, wall divisions and per-level bay counts.

The only inputs are two JSON files and a local image. No model weights, training,
network or Blender are used until the optional street build.
"""

import argparse
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np

from . import edgegrid
from .project import anchors, columns, Plate
from .trace import divisions, r, trace
from ..addresses import read
from ..compile import fingerprint
from ....receipts import atomic_write_json, sha256_file


def perspective(image, start, end, slopes):
    """Estimate convergence from straight horizontal courses at different heights."""
    left, y = start
    right, bottom = end
    d = right - left
    scale = min(1.0, 1980 / d)
    crop = image[: round(max(y, bottom)), int(left) : int(right)]
    if not crop.size:
        raise ValueError("Check the ground line")
    pic = cv2.resize(
        cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY),
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA,
    )
    lines = cv2.createLineSegmentDetector().detect(pic)[0]
    if lines is None:
        raise ValueError("Additional perspective control required")
    a, b, c, f = lines.reshape(-1, 4).astype(float).T / scale
    base = (bottom - y) / d

    def uv(pixel, row):
        t = pixel / d
        for _ in range(3):
            dz = y + base * t * d - row
            t = (pixel + dz * (slopes[0] + slopes[1] * (t - 0.5))) / d
        return t, dz

    x, z = uv(a, b)
    u, m = uv(c, f)
    # Intersect extended courses with grade in normalised coordinates. Use a
    # weighted mode so another roof slope cannot drag the answer between peaks.
    num = m - z
    den = z * (u - 0.5) - m * (x - 0.5)
    length = abs(c - a)
    mid = (m + z) * 0.5
    mask = (
        (length * scale > 26)
        & (abs(f - b) < 0.63 * length)
        & (mid > 0.16 * d)
        & (abs(num) < abs(den) * 1.44)
    )
    curve = num[mask] / den[mask]
    weights = (length[mask] / d) ** 1.37 * (mid[mask] / d) ** 0.78
    if len(curve) < 6:
        raise ValueError(
            "Too few horizontal edges. Supply curve or use a flat elevation"
        )
    search = np.arange(-1.35, 1.351, 0.002)
    density = np.exp(-np.power((search[:, None] - curve) / 0.062, 2)) @ weights
    concentration = density.max() / weights.sum()
    if concentration < 0.13:
        raise ValueError(
            "Inconsistent perspective. Check baseline and split non-planar fronts."
        )
    return r(search[np.argmax(density)]), dict(
        lines=len(curve), concentration=r(concentration)
    )


def rectify(image, controls, dividers):
    start, end = anchors(image, controls)
    mode = controls["projection"]
    info = {}
    if mode == "flat":
        slope = (0.0, 0.0)
        curve = 0.0
    elif mode == "perspective":
        slope = columns(image, start, end)
        if "curve" in controls:
            curve = float(controls["curve"])
        else:
            curve, info = perspective(image, start, end, slope)
    else:
        raise ValueError("Select a flat elevation or one perspective image")
    plate = Plate(start, end, float(controls["frontage"]), mode, curve, 0.5, slope)
    scale = image.shape[1] / controls.get("markup_width", image.shape[1])
    positions = np.array(dividers, dtype=float) * scale
    if positions.ndim != 1:
        raise ValueError("Use horizontal coordinates along the ground line")
    y = start[1] + (positions - start[0]) * (end[1] - start[1]) / plate.pixels
    cuts = divisions([0, *plate.unproject(positions, y)[0], plate.span], plate.span)
    return plate, cuts, info


def strength(image, ppm, x, z, w, h, quality):
    """Require local edge evidence before describing a grid slot as observed."""
    if quality <= 0.12:
        return 0.0
    bounds = []
    for u in (x - w / 2, x + w / 2):
        a, b = round((u - 0.122) * ppm), round((u + 0.122) * ppm)
        section = image[
            round((z - h * 0.41) * ppm) : round((z + h * 0.41) * ppm), max(0, a) : b
        ]
        if section.shape[1] < 3:
            return 0.0
        bounds.append(np.percentile(np.ptp(section, axis=1), 40))
    return r(min(0.965, min(bounds) / 94, quality / 4.2))


def material(crop, rows, ppm):
    """Estimate paint on the upper wall. Keep store fronts and the sky out."""
    keep = np.zeros(crop.shape[:2], dtype=np.uint8)
    base = round(rows[0]["bottom"] * ppm)
    top = round((rows[-1]["bottom"] + rows[-1]["height"]) * ppm)
    pad = round(0.18 * ppm)
    keep[base:top, pad:-pad] = 1
    for row in rows:
        a = round((row["bottom"] - 0.099) * ppm)
        b = round((row["bottom"] + row["height"] + 0.099) * ppm)
        for x in row["x"]:
            lo = round((x - 0.54 * row["width"]) * ppm)
            hi = round((x + 0.54 * row["width"]) * ppm)
            keep[max(0, a) : b, max(0, lo) : hi] = 0
    sample = crop[::-1][keep.astype(bool)]
    if not len(sample):
        raise ValueError("No visible wall between the windows")
    rgb = np.median(sample, axis=0)[::-1]
    coat = "plaster" if min(rgb) > 151 else "brick"
    shade = np.clip(rgb * np.array([1.028, 0.989, 1.022]), 18, 239).astype(np.uint8)
    return dict(wall=bytes(shade).hex(), coat=coat)


def measure(crop, plate, left, solution):
    ppm = plate.ppm
    width = crop.shape[1] / ppm
    image = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)[::-1]
    obs = []
    rows = []
    attic = None
    for i, (centres, z, w, h, q) in enumerate(solution):
        if i == len(solution) - 1 and len(centres) == 1:
            # One light over the cornice is the attic, not an extra body tier.
            x = r(np.clip(centres[0], 1.27, width - 1.27))
            w_fit = r(min(1.46, w, 0.415 * (2 * min(x, width - x) - 0.08) - 0.29))
            h_fit = r(min(2.38, h))
            attic = [x, r(z - h_fit * 0.5), w_fit, h_fit]
        else:
            pitch = min(np.diff(centres)) if len(centres) > 1 else width
            w_fit = r(min(w, 2.4, pitch - 0.182))
            side = max(0.558 if not i else 0.166, w_fit * 0.5 + 0.151)
            axis = np.clip(centres, side, width - side)
            if i == 0 and min(np.diff(axis)) < 1.11:
                axis = np.linspace(side, width - side, len(axis))
            rows.append(
                dict(
                    x=list(map(r, axis)),
                    bottom=r(z - h * 0.5),
                    width=w_fit,
                    height=r(h),
                )
            )
        for x in centres:
            score = strength(image, ppm, x, z, w, h, q)
            obs.append(
                [
                    (x + left - w / 2) * ppm,
                    (plate.top - z - h / 2) * ppm,
                    (x + left + w / 2) * ppm,
                    (plate.top - z + h / 2) * ppm,
                    score,
                ]
            )
    top = rows[-1]["bottom"] + rows[-1]["height"]
    eave = r(top + 0.473)
    data = dict(eave=eave, rows=rows, attic=attic, crown="cornice", apex=None)
    if attic:
        data["eave"] = r(max(top + 0.202, min(eave, attic[1] - 0.183)))
        attic[1] = r(max(attic[1], data["eave"] + 0.153))
        data.update(
            crown="bell", apex=r(max(attic[1] + attic[3] + 1.764, data["eave"] + 3.16))
        )
    return {**data, **material(crop, rows, ppm)}, obs


def run(rules, out, guide=None, desk=False):
    begin = perf_counter()
    spec = read(rules)
    continuous = spec.get("continuous", False)
    kit = spec.get("kit")
    if kit not in (None, "georgian"):
        raise ValueError("Choose georgian or omit the kit")
    if not isinstance(continuous, bool) or set(spec) - {"continuous", "kit"} != {
        "limits",
        "rows",
        "divisions",
    }:
        raise ValueError("Specify limits, rows and divisions")
    config = rules.parent / spec["limits"]
    controls = read(config)
    photo = config.parent / controls["image"]
    digest = sha256_file(photo)
    if digest != controls["image_sha256"]:
        raise ValueError("Source photograph hash changed")
    here = Path(__file__).parent
    key = fingerprint(
        [
            digest,
            controls,
            spec,
            *[
                sha256_file(here / f)
                for f in (
                    "ruler.py",
                    "continuous.py",
                    "datum.py",
                    "edgegrid.py",
                    "project.py",
                    "trace.py",
                    "plan.py",
                )
            ],
        ]
    )
    scan = out / "scan"
    model = out / "grid.json"
    if (out / "receipt.json").is_file():
        record = read(out / "receipt.json")
        if record["key"] != key or any(
            sha256_file(out / k) != h for k, h in record["files"].items()
        ):
            raise ValueError(
                "Use a new folder for changed photographs, grid rules or code"
            )
    else:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError("Keep the previous partial study")
        image = cv2.imread(str(photo))
        if image is None:
            raise ValueError("Unreadable image")
        calibrated = "datum" in controls
        if calibrated:
            from . import datum

            plate, cuts, transform, flat = datum.rectify(
                image, controls, spec["divisions"]
            )
            info = dict(height=controls["datum"]["height"], projection="four point")
        else:
            plate, cuts, info = rectify(image, controls, spec["divisions"])
            flat = plate.raster(image)
        slots = {}
        observations = []
        patches = [
            flat[:, round(plate.ppm * a) : round(plate.ppm * b)]
            for a, b in zip(cuts, cuts[1:])
        ]
        solutions = [
            edgegrid.house(patch, pattern, plate.ppm)
            for patch, pattern in zip(patches, spec["rows"], strict=True)
        ]
        if continuous:
            from .continuous import fit

            solutions = fit(patches, spec["rows"], solutions, plate.ppm)
        for i, (a, patch, solution) in enumerate(
            zip(cuts[:-1], patches, solutions, strict=True)
        ):
            slots[f"H{i + 1:02}"], sample = measure(patch, plate, a, solution)
            observations.extend(sample)
        scan.mkdir(parents=True)
        if not cv2.imwrite(str(scan / "wall.png"), flat):
            raise OSError("Unable to keep the measured elevation")
        atomic_write_json(scan / "plate.json", plate.record())
        np.save(scan / "windows.npy", np.float64(observations), allow_pickle=False)
        files = {
            f: sha256_file(scan / f) for f in ("plate.json", "windows.npy", "wall.png")
        }
        if calibrated:
            atomic_write_json(scan / "datum.json", transform)
            files["datum.json"] = sha256_file(scan / "datum.json")
        atomic_write_json(
            scan / "evidence.json",
            dict(
                key=key,
                digest=digest,
                weights=None,
                method="edge grid",
                continuous=continuous,
                kit=kit,
                rules_sha256=fingerprint(spec),
                divisions=cuts,
                controls=controls,
                files=files,
                convergence=info,
                seconds=perf_counter() - begin,
            ),
        )
        atomic_write_json(model, dict(scan=key, cuts=cuts, houses=slots))
        atomic_write_json(
            out / "receipt.json",
            dict(
                key=key,
                rules=spec,
                files={
                    f: sha256_file(out / f) for f in ("grid.json", "scan/evidence.json")
                },
            ),
        )
    directory = (
        out / "proposed" if guide is None else out / ("edit-" + sha256_file(guide)[:16])
    )
    report = trace(scan, directory, guide or model)
    if desk:
        from .desk import bundle

        bundle(scan, directory, directory / "desk")
    return dict(directory=str(directory), elapsed=perf_counter() - begin, **report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("rules", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--guide", type=Path)
    cli.add_argument("--desk", action="store_true")
    print(run(**vars(cli.parse_args())))
