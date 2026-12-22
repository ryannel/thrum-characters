"""Compare both predictions with the same incoming surface at crop resolution.

Compare first-hit triangle directions to whole-frame and separate crop fields
on precisely the previously published common sample. A missed ray fails both.
A separation over 2a rules out simultaneous agreement to a degrees.
"""
import cv2
import numpy as np
from PIL import Image

from h3_body import Camera, HERE, RAW, read
from h3_local_relief import extra
from depth.rays import face_geometry
from depth.section import Portrait, raster_camera
from raster import raster

REGIONS = dict(head=("_head", "head"), hand0=("_hand", "hand"),
               hand1=("_other", "other hand"), foot0=("_footA", "foot A"),
               foot1=("_footB", "foot B"))


def crop_camera(frame, size, box, shape):
    """Project into the original sensor window, with no crop-specific camera fit."""
    x, y, r, b = box
    h, w = shape
    cw, ch = size
    fh, fw = frame["shape"]
    if (not (0 <= x < r <= cw and 0 <= y < b <= ch) or
            cw*fh != ch*fw or (r-x)*h != (b-y)*w):
        raise ValueError("Incompatible crop and registered camera")
    zoom = w/(r-x)
    model = Portrait if "inverse_distance" in frame["camera"] else Camera
    return model(**frame["camera"]).resample(cw/fw*zoom, (x*zoom, y*zoom))


def directions(points):
    v = np.asarray(points, np.float64)
    norm = np.linalg.norm(v, axis=1, keepdims=True)
    if not np.isfinite(v).all() or np.any(norm < 1.e-6):
        raise ValueError("Invalid normal")
    return v/norm


def agreement(full, local, actual, limit=5.):
    """Whole-frame and local directions are unit vectors. Zero represents a miss."""
    if not 0 < limit < 90:
        raise ValueError("Use a positive acute angle")
    a, b = np.cos(np.radians([limit, limit*2]))
    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)
    first, second = dot(full, actual) >= a-1.e-12, dot(local, actual) >= a-1.e-12
    # Leave numerical ties on the possible side of the bound.
    conflict = dot(full, local) < b - 1.e-9
    if np.any(conflict & first & second):
        raise ValueError("Inconsistent direction measurements")
    return first, second, conflict


def inspect(mask, whole, local, hit, normals):
    """Use a zero vector for a miss so neither acute-angle comparison passes."""
    ids = hit[mask]
    visible = ids >= 0
    actual = np.zeros((len(ids), 3), np.float64)
    actual[visible] = directions(normals[ids[visible]])
    first, second, conflict = agreement(directions(whole[mask]), directions(local[mask]), actual)
    stats = dict(valid=len(ids), missing=int((~visible).sum()), whole=int(first.sum()),
                 crop=int(second.sum()), both=int((first & second).sum()), conflict=int(conflict.sum()))
    # Show the upper bound from the two input fields. Geometry, including
    # missing triangles, must have no influence on the conflict mask.
    comparison = np.zeros(mask.shape, np.uint8)
    comparison[mask] = 1 + conflict.astype(np.uint8)
    return stats, comparison


def audit(cache, frame, mesh, detail):
    # The historical publisher installs its private reference-bank imports.
    # The camera math and bare decision check should have no such side effect.
    from h3_local import check, sample, unit

    job, name = frame["job"], frame["name"]
    base = RAW / job
    tiles = extra(job, read(HERE/"h3-sensors.json")[job])
    regions = dict(read(base/"fields.json")["regions"], **tiles)
    result = {}
    triangles = face_geometry(mesh.xyz, mesh.faces)[0] @ Camera(**frame["camera"]).R.T
    with (np.load(base/"fields.npz", allow_pickle=False) as main,
          np.load(base/"tiles.npz", allow_pickle=False) as more,
          Image.open(base/"image.png") as original):
        n = unit(main["normal"])
        z = main["pointmap"][:, :, 2]
        for region, (suffix, label) in REGIONS.items():
            previous = detail[name+" "+label]
            box = regions[suffix]["box"]
            window = previous["window"]
            if previous["job"] != job or window["box"] != box or list(original.size) != previous["size"]:
                raise ValueError("Different colour sample")
            readings = more if suffix in tiles else main
            local = unit(readings["normal"+suffix]), readings["pointmap"+suffix][:, :, 2]
            shape = local[1].shape
            whole = unit(sample(n, box, shape, original.size)), sample(z, box, shape, original.size)
            rgb = original.crop(box).convert("RGB").resize(shape[::-1], Image.Resampling.LANCZOS)
            prior, first, second, warm = check(whole, local, np.asarray(rgb))
            if any(window[key] != prior[key] for key in ("common", "normal")):
                raise ValueError("Published crop agreement changed")
            mask = cv2.erode((first & second & warm).astype("uint8"), np.ones((9, 9), np.uint8)).astype(bool)
            if int(mask.sum()) != window["common"] or shape != (1024, 768):
                raise ValueError("Different common sample")
            camera = crop_camera(frame, original.size, box, shape)
            hit, _, _ = raster(camera.project(mesh.xyz), mesh.faces, *shape[::-1])
            score, labels = inspect(mask, whole[0], local[0], hit, triangles)
            colors = np.array([[12, 19, 23], [105, 154, 151], [255, 193, 81]], np.uint8)
            ok, png = cv2.imencode(".png", colors[labels][:, :, ::-1])
            if not ok:
                raise ValueError("Cannot save comparison")
            result[region] = dict(score, box=box, image=cache.blob(png.tobytes(), "png"))
    return result
