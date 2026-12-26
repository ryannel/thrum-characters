"""Independent visible point checks from level exposures to underside cameras.

Recorded manually on original crops. Point order is screen-left and screen-right
on the front. Omit the far side where occlusion makes a location ambiguous.
"""

from PIL import Image, ImageDraw
import numpy as np
from krea_landmarks import CHECK, LEVEL, OUT, HOME, bank, camera, solve, verify
from krea_review import publish, digest
from krea_repeat import VIEWS10, CAMERAS
from krea_trial import link

LABELS = [
    "pupil_L",
    "pupil_R",
    "outer_L",
    "inner_L",
    "inner_R",
    "outer_R",
    "nostril_L",
    "nostril_R",
    "mouth_L",
    "mouth_R",
]
MARKS = {
    "facecast": {
        "front": [
            [615, 1003],
            [996, 1001],
            [538, 1015],
            [715, 1028],
            [909, 1026],
            [1072, 1014],
            [779, 1233],
            [891, 1234],
            [644, 1371],
            [979, 1363],
        ],
        "quarter": [
            [339, 1008],
            [607, 1001],
            None,
            [416, 1034],
            [554, 1031],
            [687, 1011],
            None,
            [445, 1236],
            None,
            [593, 1381],
        ],
        "rightquarter": [
            [1000, 1001],
            [1272, 997],
            [918, 1019],
            [1071, 1030],
            [1211, 1021],
            None,
            [1215, 1239],
            None,
            [1024, 1377],
            None,
        ],
        "lowleft": [
            None,
            [607, 568],
            None,
            None,
            [547, 639],
            [683, 549],
            None,
            [435, 710],
            None,
            [605, 790],
        ],
        "lowright": [
            [1000, 578],
            None,
            [910, 562],
            [1073, 652],
            None,
            None,
            [1211, 740],
            None,
            [1027, 817],
            None,
        ],
    },
    "spacing": {
        "front": [
            [493, 801],
            [798, 800],
            [430, 815],
            [570, 820],
            [730, 817],
            [866, 813],
            [628, 988],
            [711, 987],
            [519, 1104],
            [787, 1097],
        ],
        "quarter": [
            [287, 811],
            [495, 801],
            None,
            [336, 827],
            [449, 822],
            [564, 811],
            None,
            [360, 991],
            None,
            [494, 1100],
        ],
        "rightquarter": [
            [799, 803],
            [995, 801],
            [745, 818],
            [853, 819],
            [966, 820],
            None,
            [965, 994],
            None,
            [814, 1106],
            None,
        ],
        "lowleft": [
            None,
            [488, 461],
            None,
            None,
            [441, 504],
            [558, 447],
            None,
            [349, 563],
            None,
            [485, 628],
        ],
        "lowright": [
            [806, 468],
            None,
            [741, 452],
            [864, 525],
            None,
            None,
            [967, 589],
            None,
            [810, 646],
            None,
        ],
    },
}
CROPS = {"lowleft": (189, 368, 633, 709), "lowright": (644, 368, 1088, 709)}


def fit(marks, projections):
    """Triangulate using only level observations. No post-fit alignment."""
    out = {}
    for v in ("lowleft", "lowright"):
        r, t = projections[v]
        result = {}
        for i, k in enumerate(LABELS):
            point = marks[v][i]
            if point is None:
                continue
            base = {
                side: np.array([marks[side][i]])
                for side in LEVEL
                if marks[side][i] is not None
            }
            if len(base) < 2:
                raise ValueError("Need two level observations for " + k)
            xyz = solve(projections, base, list(base))[0]
            xy = xyz @ r.T + t
            delta = xy - point
            # Gain bound from perturbing each input coordinate by one pixel.
            system = np.vstack([projections[b][0] for b in base])
            bound = np.abs(r @ np.linalg.pinv(system)).sum(1) + 1
            result[k] = dict(
                visible=list(base),
                observed=point,
                predicted=xy.round(3).tolist(),
                offset=delta.round(3).tolist(),
                distance=round(float(np.linalg.norm(delta)), 3),
                maxCoordinateGain=bound.round(3).tolist(),
            )
        if len(result) != 5:
            raise ValueError("Expected five near landmarks")
        errors = np.array([item["distance"] for item in result.values()])
        out[v] = dict(
            points=result,
            medianPx=float(np.median(errors)),
            maximumPx=float(errors.max()),
        )
    return out


def audit(prefix):
    marks = MARKS[prefix]
    views = {}
    originals = {}
    names = {}
    for v in CHECK:
        name = prefix + v
        info = verify(name)
        im = Image.open(HOME / (name + ".png"))
        originals[name] = dict(photo=info["photo"], size=list(im.size))
        names[VIEWS10[CAMERAS.index(v)]] = name
        views[v] = camera(v, im.size)
        if len(marks[v]) != len(LABELS):
            raise ValueError(v)
    errors = fit(marks, views)
    k = next(iter(originals.values()))["size"][0] / 1280
    side = []
    overlays = {}
    titles = {}
    for v in CHECK:
        name = prefix + v
        with Image.open(HOME / (name + ".png")) as photo:
            im = photo.convert("RGB")
        draw = ImageDraw.Draw(im)
        if v in errors:
            for d in errors[v]["points"].values():
                a, b = d["observed"], d["predicted"]
                draw.line([tuple(a), tuple(b)], fill="#17202A", width=4)
                draw.line([tuple(a), tuple(b)], fill="#FAFCF9", width=2)
                x, y = b
                draw.ellipse(
                    (x - 6, y - 6, x + 6, y + 6),
                    fill="#ff774c",
                    outline="#202733",
                    width=2,
                )
        for p in marks[v]:
            if p is None:
                continue
            x, y = p
            draw.ellipse(
                (x - 4, y - 4, x + 4, y + 4), fill="#35fadb", outline="#131b2b", width=1
            )
        n = "fiducial" + name
        p = HOME / (n + ".png")
        if p.with_suffix(".sent").exists():
            raise ValueError("Protect original")
        im.save(p, compress_level=2)
        overlays[n] = dict(photo=digest(p), size=list(im.size))
        titles[VIEWS10[CAMERAS.index(v)]] = n
        if v in errors:
            area = im.crop(tuple(round(b * k) for b in CROPS[v]))
            side.append(area.resize((511, 392), Image.Resampling.LANCZOS))
    plate = Image.new("RGB", (1028, 392), "#182028")
    for x, pic in zip((0, 517), side):
        plate.paste(pic, (x, 0))
    plate.save(HOME / ("follow/marks-" + prefix + ".png"))
    a = publish(prefix + " views", names, originals)
    b = publish(prefix + " checks", titles, overlays)
    data = dict(
        labelOrder=LABELS,
        marks=marks,
        scale=k,
        source=originals,
        checks=errors,
        urls=[link(a, b, "Fit", angle) for angle in ("Low L", "Low R")],
    )
    (OUT / ("marks-" + prefix + ".json")).write_bytes(bank.encode(data))
    print(prefix, [(v, d["medianPx"], d["maximumPx"]) for v, d in errors.items()])
    return data


if __name__ == "__main__":
    for prefix in MARKS:
        audit(prefix)
