"""Supplementary body texture witnesses. Never used to select or change an approval."""

import argparse
import json
import cv2
import numpy as np
from bank import BANK, REVIEW, updating, image
from challenge import mesh
from depth.camera import Camera
from depth.rays import face_geometry
from raster import raster, sample
from refits import record
from sets import reviewed, DEVELOPMENT, TEST
from reference_views import load
from sculpt.store import Cache, encode
from texture import rgb, correlation, bandpass

# Front or rear camera, X as fraction of height, fraction down from crown.
# Use geometry and the existing colour selector only to locate each window.
SITES = {
    "Upper back": ("Rear", 0.038, 0.222),
    "Waist": ("Front", -0.044, 0.379),
    "Forearm": ("Front", -0.168, 0.421),
    "Thigh": ("Front", -0.055, 0.633),
    "Shin": ("Front", -0.055, 0.815),
}
CROP = 64
PAD = 16
SIDE = CROP + 2 * PAD
BANDS = {"broad": (2.8, 8.0), "middle": (1.2, 2.8), "fine": (0.4, 1.2)}


def project(points, view):
    p = view["camera"].project(points)
    p[..., :2] = (p[..., :2] + 0.5) * view["factor"] - 0.5
    return p


def camera_view(name, frame, surface, source, approval):
    colour = rgb(source["frames"][name])
    use = rgb({"images": {"colour": approval["transfer"][name]["mask"]}})[:, :, 0] > 128
    h, w = colour.shape[:2]
    frame_h, frame_w = frame["shape"]
    camera = Camera(**frame["camera"])
    view = dict(
        camera=camera,
        factor=np.array([w / frame_w, h / frame_h]),
        rgb=colour,
        angle=name,
        use=use,
    )
    tri, _, depth = raster(project(surface.xyz, view), surface.faces, w, h)
    view.update(tri=tri, z=depth)
    return view


def match(source, target, normals, x, y):
    # Reproject the actual first ray from the source camera into another.
    ids = source["tri"][y, x]
    p = (np.stack([x, y], -1) + 0.5) / source["factor"] - 0.5
    local = np.concatenate((p, source["z"][y, x, None]), axis=-1)
    world = source["camera"].unproject(local)
    projected = project(world, target)
    q = projected[..., :2]
    h, w = target["use"].shape
    u, v = np.moveaxis(np.rint(q).astype(int), -1, 0)
    inside = (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1)
    u, v = np.clip(u, 0, w - 1), np.clip(v, 0, h - 1)
    facing = np.minimum(
        normals[ids] @ source["camera"].R[2], normals[ids] @ target["camera"].R[2]
    )
    eps = 2.0 / (target["camera"].scale * target["factor"][1])
    selected = (
        (ids >= 0)
        & inside
        & source["use"][y, x]
        & target["use"][v, u]
        & (facing >= 0.42)
        & (np.abs(target["z"][v, u] - projected[..., 2]) <= eps)
    )
    return q, selected


def capacity(valid):
    """Largest odd square fully contained in the valid ray set."""
    dt = cv2.distanceTransform(np.pad(valid.astype("uint8"), 1), cv2.DIST_C, 3)
    return max(0, 2 * int(dt.max()) - 1)


def witness(source, target, normals, position, height):
    # Rank by the distance to a predeclared site, with an image-space guard
    # around the requested centre. A missing window stays missing.
    origin = np.rint(
        project(np.array([position[0], 0.5 - position[1], 0]) * height, source)[:2]
    ).astype(int)
    h, w = source["use"].shape
    x0, y0 = np.maximum(origin - 176, 0)
    x1, y1 = np.minimum(origin + 176, [w, h])
    if min(x1 - x0, y1 - y0) < SIDE:
        return None, 0
    y, x = np.mgrid[y0:y1, x0:x1]
    q, valid = match(source, target, normals, x, y)
    # Reserve room for filters and a bounded shift. Every displayed and scored
    # pixel has a usable sample in both images before any photometric search.
    good = (
        cv2.erode(
            valid.astype("uint8"),
            np.ones((SIDE, SIDE), "uint8"),
            anchor=(SIDE // 2, SIDE // 2),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    largest = capacity(valid)
    if not good.any():
        return None, largest
    distance = (x - origin[0]) ** 2 + (y - origin[1]) ** 2
    distance[~good] = 10**8
    j, i = np.unravel_index(distance.argmin(), distance.shape)
    iy, ix = int(y[j, i]), int(x[j, i])
    r = SIDE // 2
    coords = q[j - r : j + r, i - r : i + r]
    if not valid[j - r : j + r, i - r : i + r].all():
        raise ValueError("Invalid ray in selected patch")
    return dict(
        squaredDistance=int(distance[j, i]),
        xy=(ix, iy),
        grid=coords,
        target=target,
    ), largest


def differences(a, b):
    # Keep one fixed projection and a separate translation chosen on broad
    # structure alone. The target helped fit its camera, so these are fit checks.
    plain = {}
    shifted = {}
    for k, scales in BANDS.items():
        first = bandpass(a, scales)[PAD:-PAD, PAD:-PAD]
        other = bandpass(b, scales)
        if k == "broad":
            scores = cv2.matchTemplate(other[6:-6, 6:-6], first, cv2.TM_CCOEFF_NORMED)
            j, i = np.unravel_index(scores.argmax(), scores.shape)
            dx, dy = int(i) - 10, int(j) - 10
        plain[k] = round(correlation(first, other[PAD:-PAD, PAD:-PAD]), 5)
        shifted[k] = round(
            correlation(first, other[PAD + dy : dy - PAD, PAD + dx : dx - PAD]), 5
        )
    delta = np.abs(a[PAD:-PAD, PAD:-PAD] - b[PAD:-PAD, PAD:-PAD]).mean(2)
    return dict(
        fixed=plain,
        aligned=shifted,
        offset=[dx, dy],
        medianMeanChannelGap=round(float(np.median(delta)), 3),
    )


def store(cache, chip):
    def save(a):
        return image(cache, np.rint(a[PAD:-PAD, PAD:-PAD]).clip(0, 255).astype("uint8"))

    return dict(
        colour=save(chip),
        **{
            k: save(128 + bandpass(chip, scales) * gain)
            for (k, scales), gain in zip(BANDS.items(), [7, 19, 36], strict=True)
        },
    )


def study(name):
    stamp = reviewed()[name]["report"]
    report = load(stamp)
    metadata = load(report["keys"]["contour"])
    if metadata["name"] != name:
        raise ValueError("Wrong set")
    surface = mesh(record(report["rough"]["models"]["rear6-fit"]["key"]))
    normals, _ = face_geometry(surface.xyz, surface.faces)
    cameras = report["rough"]["cameras"]
    cache = Cache(BANK, False)
    windows = {}
    squares = {site: {} for site in SITES}
    tags = {
        "body-source": "Body sample · primary",
        "body-warp": "Body sample · oblique",
        "body-half": "Body sample · reduced",
    }
    frames = {k: {} for k in tags}
    half = load(report["keys"][report["roles"][2]])
    for ref, obliques in [("Rear", ["L 135", "R 135"]), ("Front", ["L 45", "R 45"])]:
        a = camera_view(ref, cameras[ref], surface, metadata, report)
        reduced_colour = rgb(half["frames"][ref])
        selected = {site: None for site, spec in SITES.items() if spec[0] == ref}
        for angle in obliques:
            b = camera_view(angle, cameras[angle], surface, metadata, report)
            for site, best in selected.items():
                sample_box, width = witness(
                    a, b, normals, SITES[site][1:], report["height"]
                )
                squares[site][angle] = width
                if sample_box is not None and (
                    best is None
                    or sample_box["squaredDistance"] < best["squaredDistance"]
                ):
                    selected[site] = sample_box
        for site, choice in selected.items():
            if choice is None:
                windows[site] = None
                continue
            x, y = choice["xy"]
            r = SIDE // 2
            chip = a["rgb"][y - r : y + r, x - r : x + r].astype("f")
            other = choice["target"]
            second = sample(other["rgb"], choice["grid"], cv2.INTER_CUBIC).astype("f")
            # Reduce on the original sheet's actual 2x2 grid, then return to
            # the original locations. This is a control with exact registration.
            grid_y, grid_x = np.mgrid[y - r : y + r, x - r : x + r]
            grid = (np.stack([grid_x, grid_y], -1) + 0.5) * 0.5 - 0.5
            reduced = sample(reduced_colour, grid, cv2.INTER_CUBIC).astype("f")
            xy = np.rint(choice["grid"][r, r]).astype(int).tolist()
            windows[site] = dict(
                pair=[
                    dict(angle=ref, pixel=[x, y]),
                    dict(angle=other["angle"], pixel=xy),
                ],
                distanceFromTargetPx=round(
                    float(np.sqrt(choice["squaredDistance"])), 2
                ),
                oblique=differences(chip, second),
                reduced=differences(chip, reduced),
            )
            for k, block in zip(tags, [chip, second, reduced], strict=True):
                frames[k][site] = dict(
                    images=store(cache, block),
                    thumb=metadata["frames"][
                        other["angle"] if k == "body-warp" else ref
                    ]["thumb"],
                    box=[0, 0, CROP, CROP],
                )
        del a, b, selected
    labels = [k for k in SITES if windows.get(k)]
    if not labels:
        raise ValueError("No body windows meet visibility constraints")
    shared = dict(
        report=stamp,
        source=report["keys"]["contour"],
        windows=windows,
        largestOddSquare=squares,
        mesh=report["rough"]["models"]["rear6-fit"]["glb"],
        boxes={k: f["box"] for k, f in metadata["frames"].items()},
    )
    entries = {}
    for role, tiles in frames.items():
        row = dict(
            role=role,
            name=name,
            inputs=metadata["inputs"],
            views=labels,
            kind="detail",
            frames=tiles,
            stats={},
            size=metadata["size"],
            bodySamples=shared,
        )
        code = cache.blob(encode(row), "json").split(".")[0]
        entries[role] = dict(
            key=code, title=tags[role], views=labels, kind="detail", report=stamp
        )
    with updating(REVIEW / "catalog.json") as index:
        if load(index[name]["contour"]["review"])["report"] != stamp:
            raise ValueError("Selected set changed")
        index[name].update(entries)
    return dict(keys={k: v["key"] for k, v in entries.items()}, **shared)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names", nargs="+", choices=DEVELOPMENT + TEST)
    print(json.dumps({n: study(n) for n in cli.parse_args().names}, indent=2))
