"""Estimate camera redundancy on saved rough surfaces. No material is synthesised."""

import argparse
import json
import numpy as np
from bank import BANK, REVIEW, updating, image
from challenge import mesh
from layouts import PARENTS
from measure import ORBIT, CARDINAL
from refits import record, study
from reference_views import mask, material_masks, load
from texture import sheet, rgb
from depth.rays import face_geometry
from depth.camera import Camera
from raster import raster, sample
from sculpt.store import Cache, encode

# One geometry, many source subsets. Six means the two rear obliques plus cardinals.
RINGS = {"four": CARDINAL, "six": CARDINAL + ["L 135", "R 135"], "eight": ORBIT[:8]}
COLOURS = np.array(
    [
        [66, 81, 92],  # no eligible observation
        [251, 184, 81],  # one
        [76, 206, 176],  # two or more
        [229, 98, 141],  # contradicted by a blue observation
        [111, 149, 218],  # coverage only
        [105, 110, 124],  # dedicated head
    ],
    "uint8",
)
CUT = float(np.cos(np.radians(70)))


def projected(points, directions, camera, shape, grid, z, eligible, blue, colour):
    """Classify a sample only if it faces the camera, is in frame and passes a Z test."""
    p = camera.project(points)
    h, w = shape
    q = (p[:, :2] + 0.5) * (grid / np.array([w, h])) - 0.5
    x, y = np.rint(q).astype(int).T
    cosine = directions @ camera.R[2]
    selected = (cosine >= CUT) & (x >= 0) & (x < grid[0]) & (y >= 0) & (y < grid[1])
    i = np.flatnonzero(selected)
    # Bound depth error from rounding to the nearest pixel at the steepest angle.
    eps = 2.0 / (camera.scale * grid[1] / h)
    selected[i] &= np.abs(z[y[i], x[i]] - p[i, 2]) <= eps
    i = np.flatnonzero(selected)
    support = np.zeros(len(x), "f")
    covered = np.zeros(len(x), bool)
    support[i] = cosine[i] * eligible[y[i], x[i]]
    covered[i] = blue[y[i], x[i]]
    return support, covered, sample(colour, q)


def summaries(weights, ratings, blocked, colours):
    """Weight each triangle by its area. A disagreeing blue view vetoes transfer."""
    area = weights.sum()
    if not area:
        raise ValueError("Empty region")

    def share(m):
        return round(float(weights[m].sum() / area), 5)

    counts = np.sum(ratings > 0, axis=0)
    conflict = blocked.any(axis=0)
    any_view = (counts > 0) & ~conflict
    repeat = (counts >= 2) & ~conflict
    cls = np.minimum(counts, 2)
    cls[conflict] = np.where(counts[conflict] > 0, 3, 4)
    i = np.flatnonzero(repeat)
    a, b = np.argsort(ratings[:, i], axis=0, kind="stable")[-2:]
    delta = np.abs(colours[a, i].astype("f") - colours[b, i]).mean(axis=1)
    order = np.argsort(delta)
    cdf = np.cumsum(weights[i][order])

    def quantile(frac):
        if not len(cdf) or not cdf[-1]:
            return None
        return round(float(delta[order][np.searchsorted(cdf, cdf[-1] * frac)]), 2)

    return dict(
        observed=share(counts > 0),
        conflict=share(cls == 3),
        blueOnly=share(cls == 4),
        none=share(cls == 0),
        single=share(cls == 1),
        supported=share(any_view),
        repeated=share(repeat),
        medianRgbGap=quantile(0.5),
        p90RgbGap=quantile(0.9),
    ), cls


def inspect(surf, cameras, visible, height, render=False):
    normals, areas = face_geometry(surf.xyz, surf.faces)
    centres = surf.xyz[surf.faces].mean(1)
    down = 0.5 - centres[:, 1] / height
    side = np.abs(centres[:, 0]) / height
    body = down >= 0.14
    weights = areas * body
    scores, covered, samples = [], [], []
    for c, (colour, eligible, blue) in zip(cameras, visible, strict=True):
        cam = Camera(**c["camera"])
        h, w = c["shape"]
        grid = np.array(colour.shape[:2][::-1])
        if eligible.shape != colour.shape[:2] or blue.shape != eligible.shape:
            raise ValueError("Colour selector differs in shape")
        xyz = cam.project(surf.xyz)
        xyz[:, :2] = (xyz[:, :2] + 0.5) * (grid / [w, h]) - 0.5
        z = raster(xyz, surf.faces, *map(int, grid))[2]
        s, b, values = projected(
            centres, normals, cam, (h, w), grid, z, eligible, blue, colour
        )
        scores.append(s)
        covered.append(b)
        samples.append(values)
    s, b, c = map(np.asarray, (scores, covered, samples))
    result, labels = {}, {}
    for key, subset in RINGS.items():
        ids = [ORBIT.index(v) for v in subset]
        result[key], labels[key] = summaries(weights, s[ids], b[ids], c[ids])
        labels[key][~body] = 5
    parts = {
        "centreFront": (side < 0.02)
        & (centres[:, 2] > 0)
        & (down >= 0.23)
        & (down < 0.30),
        "upperBack": (side < 0.09)
        & (centres[:, 2] < 0)
        & (down >= 0.16)
        & (down < 0.34),
        "sidesAtHip": (side >= 0.055)
        & (side < 0.111)
        & (down >= 0.43)
        & (down < 0.535),
        "outerWristBand": (side >= 0.135) & (down >= 0.43) & (down < 0.61),
        "ankleAndFoot": down >= 0.92,
    }
    result["bands"] = {
        key: summaries(weights * region, s, b, c)[0] if weights[region].sum() else None
        for key, region in parts.items()
    }
    if not render:
        return result, {}
    # Keep one traceable disagreement per region. Choose an interior triangle by
    # projected area in both images. These are examples, not additional tests.
    result["examples"] = {}
    for key, region in parts.items():
        ids = np.flatnonzero(region & (labels["eight"] == 3))
        if not len(ids):
            continue
        seen = (
            np.stack([normals[ids] @ Camera(**v["camera"]).R[2] for v in cameras])
            * b[:, ids]
        )
        index = int(np.argmax(areas[ids] * s[:, ids].max(0) * seen.max(0)))
        tri = int(ids[index])
        pair = []
        for i in [int(s[:, tri].argmax()), int(seen[:, index].argmax())]:
            frame = cameras[i]
            canvas = visible[i][0]
            uv = Camera(**frame["camera"]).project(centres[tri])[:2]
            xy = (uv + 0.5) * np.array(canvas.shape[:2][::-1]) / frame["shape"][
                ::-1
            ] - 0.5
            x, y = map(int, np.rint(xy))
            pair.append(
                dict(angle=frame["name"], pixel=[x, y], rgb=canvas[y, x].tolist())
            )
        result["examples"][key] = dict(triangle=tri, pair=pair)
    return result, labels


def observe(row):
    for name in ORBIT[:8]:
        f = row["frames"][name]
        colour = rgb(f)
        blue, _, use = material_masks(colour, mask(f), f["box"])
        yield colour, use, blue


def plot(surface, frames, labels):
    cache = Cache(BANK, False)
    out = {}
    for c in frames:
        h, w = c["shape"]
        camera = Camera(**c["camera"])
        hit = raster(
            camera.resample(2).project(surface.xyz), surface.faces, 2 * w, 2 * h
        )[0]
        ok = hit >= 0
        y, x = np.nonzero(ok)
        paths = {}
        for channel, cls in labels.items():
            palette = COLOURS[cls]
            data = np.full((*ok.shape, 3), [14, 21, 24], "uint8")
            data[ok] = palette[hit[ok]]
            paths[channel] = image(cache, data)
        out[c["name"]] = dict(
            images=paths,
            box=list(map(int, [x.min(), y.min(), np.ptp(x) + 1, np.ptp(y) + 1])),
            camera=c["camera"],
            shape=c["shape"],
        )
    return out


def evaluate(name, role, approved=None):
    parent = PARENTS[role]
    colour, code = sheet(name, parent)
    if colour["views"] != ORBIT[:8]:
        raise ValueError("An eight-view body ring is required")
    registered, fields = sheet(name, role)
    if registered["inputs"]["parent"] != colour["inputs"]["files"]["colour"]:
        raise ValueError("Unmatched colour source")
    rings = [study(name, role, n) for n in ("rear6", 8)]
    if any(v["issues"] for v in rings):
        raise ValueError("Unresolved rough export")
    inputs = dict(
        colour=code,
        relaxed=rings[0]["builds"]["fit"],
        strict=rings[0]["builds"]["both"],
        cameraFit=rings[1]["builds"]["fit"],
    )
    cameras = record(inputs["cameraFit"])["frames"]
    if [f["name"] for f in cameras] != ORBIT[:8]:
        raise ValueError("Camera order")
    height = colour["inputs"]["height"]
    data = list(observe(colour))
    surveys = {}
    for key in ["relaxed", "strict"]:
        surface = mesh(record(inputs[key]))
        surveys[key], labels = inspect(surface, cameras, data, height, key == "relaxed")
        if labels:
            frames = plot(surface, cameras, labels)
    for angle, frame in frames.items():
        # A map is a diagnostic on a 2x enlargement of the fit grid. Keep the
        # filmstrip tied to the native source, never show it as observed colour.
        frame["thumb"] = colour["frames"][angle]["thumb"]
    label = "survey-" + parent
    analysis = dict(
        inputs=inputs,
        groups=RINGS,
        probes=surveys,
        boxes={k: f["box"] for k, f in colour["frames"].items()},
    )
    if approved:
        report = load(approved)
        if (
            report["name"] != name
            or report["keys"][parent] != code
            or report["keys"][role] != fields
            or report["roles"][2] != role
        ):
            raise ValueError("Selected references differ")
        for variant, tag in [
            ("strict", "rear6-both"),
            ("relaxed", "rear6-fit"),
            ("cameraFit", "8-fit"),
        ]:
            if record(inputs[variant])["glb"] != report["rough"]["models"][tag]["glb"]:
                raise ValueError("Different rough mesh")
        label = "survey-approved"
        analysis.update(report=approved, normals=report["bodyNormal"])
    row = dict(
        role=label,
        name=name,
        inputs=colour["inputs"],
        views=ORBIT[:8],
        kind="body",
        frames=frames,
        stats={},
        size=colour["size"],
        survey=analysis,
    )
    stamp = Cache(BANK, False).blob(encode(row), "json").split(".")[0]
    f = REVIEW / "catalog.json"
    with updating(f) as catalog:
        if catalog[name][parent]["key"] != code:
            raise ValueError("Source changed during surface check")
        catalog[name][label] = dict(
            key=stamp,
            kind="body",
            views=ORBIT[:8],
            title="Surface coverage · " + ("approved" if approved else parent),
        )
        if approved:
            catalog[name][label]["report"] = approved
    return dict(key=stamp, **analysis)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name")
    cli.add_argument("roles", nargs="+", choices=[*PARENTS, "approved"])
    args = cli.parse_args()
    results = {}
    for role in args.roles:
        if role == "approved":
            from sets import reviewed

            stamp = reviewed()[args.name]["report"]
            results[role] = evaluate(args.name, load(stamp)["roles"][2], approved=stamp)
        else:
            results[role] = evaluate(args.name, role)
    print(json.dumps(results, indent=2))
