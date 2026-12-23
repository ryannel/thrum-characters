"""Audit TRELLIS.2 shape in physical units. Neither profile influences the fit."""

import argparse, os, sys, json, time, hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/trellis91"
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "proof/85-shape")]
os.environ["THRUM_OFFLINE"] = "1"
from compare import profile, references, baseline
from base import unit, normals, triangles
from raster import raster, interp
from landmarks import measure


def stats(v, f):
    edges = np.sort(np.stack((f, np.roll(f, 1, 1)), 2).reshape(-1, 2), 1)
    ids, count = np.unique(
        edges[:, 0].astype("int64") * len(v) + edges[:, 1], return_counts=True
    )
    links = coo_matrix(
        (np.ones(len(ids), "b"), (ids // len(v), ids % len(v))), shape=(len(v), len(v))
    )
    parts, labels = connected_components(links, directed=False)
    sizes = np.bincount(labels[f[:, 0]])
    return dict(
        vertices=len(v),
        triangles=len(f),
        components=int(np.count_nonzero(sizes)),
        unreferenced=int(parts - np.count_nonzero(sizes)),
        outsideLargest=int(len(f) - sizes.max()),
        boundaryEdges=int((count == 1).sum()),
        nonManifoldEdges=int((count > 2).sum()),
    )


def read(d, size):
    source = d / f"mesh{size}.npz"
    record = json.loads(source.with_suffix(".json").read_text())
    if record["output"] != hashlib.sha256(source.read_bytes()).hexdigest():
        raise ValueError(f"Stale mesh {source}")
    raw = np.load(source)
    v = raw["v"][:, [0, 2, 1]] * [1.0, 1.0, -1.0]
    f = raw["f"]
    return v, f


def winding(v, f):
    """Propagate winding only over two-face edges. Keep the original shape."""
    import ctypes as ct
    from native_build import shared_object

    lib = ct.CDLL(
        str(
            shared_object(
                Path(__file__).with_name("orient.cpp"),
                CACHE / "orient.so",
                ["-std=c++17", "-O3", "-shared", "-fPIC"],
                stdlib=True,
            )
        )
    )
    lib.orient.argtypes = [ct.c_int] + [ct.c_void_p] * 4
    if not (
        v.ndim == 2
        and f.ndim == 2
        and v.shape[1] == f.shape[1] == 3
        and f.min() >= 0
        and f.max() < len(v)
    ):
        raise ValueError("Invalid mesh")
    x = np.ascontiguousarray(v, "d")
    tri = np.array(f, order="C", dtype="i", copy=True)
    report = np.zeros(4, "i")
    # First-hit faces supply an independent sign constraint. They see only
    # this mesh and never any of the input or check images.
    votes = np.zeros(len(f), "i")
    for yaw, pitch in [(a, e) for a in range(0, 360, 60) for e in (-32, 32)] + [
        (0, -85),
        (0, 85),
        (0, 0),
    ]:
        rot = Rotation.from_euler("yx", [yaw, pitch], degrees=True).as_matrix()
        frame = (x @ rot.T).astype("f")
        hit, _, _ = raster(frame * 960 + 576, tri, 1152)
        ids = hit[hit >= 0]
        a, b, c = frame[tri[ids], :2].transpose(1, 0, 2)
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
            c[:, 0] - a[:, 0]
        )
        votes += np.bincount(ids, weights=np.sign(area), minlength=len(f)).astype("i")
    lib.orient(
        len(tri), x.ctypes.data, tri.ctypes.data, report.ctypes.data, votes.ctypes.data
    )
    return tri, {
        "exteriorFaces": int(np.count_nonzero(votes)),
        **dict(
            zip(
                ["inconsistentEdges", "conflicts", "groups", "flipped"], report.tolist()
            )
        ),
    }


def clay(v, tri, nor, yaw, pitch, key, scale, w, h, offset):
    rot = Rotation.from_euler("yx", [yaw, pitch], degrees=True).as_matrix()
    q = (v + offset) @ rot.T
    hit, b, z = raster(q * [scale, -scale, 1] + [w / 2, h / 2, 0], tri, w, h)
    active = hit >= 0
    n = unit(interp(nor, tri, hit[active], b[active]) @ rot.T)
    diffuse = np.maximum(0, n @ unit(np.array([key, 0.58, 0.61])))
    edge = np.maximum(0, n @ unit(np.array([-key, 0.28, -0.45])))
    image = np.zeros((h, w, 3), "B") + [33, 42, 52]
    image[active] = np.clip(
        np.sqrt(0.11 + 0.83 * diffuse + 0.23 * edge)[:, None] * [226, 209, 187], 0, 255
    )
    return Image.fromarray(image.astype("B")), z


def landmarks(v, f, d):
    # Dense geometry often lacks an iris. Use both canthi and the nose on
    # a front-lit clay. Register frontal scale against the corresponding
    # source points. A failure is an observation, never an artist override.
    nor = normals(v, f)
    center = -(v.max(0) + v.min(0)) / 2
    scale = 720 / np.ptp(v, axis=0).max()
    p = d / "clay.png"
    im, z = clay(v, f, nor, 0, 0, -0.46, scale, 800, 800, center)
    im.save(p)
    measure([p], optional=True)
    pts = np.asarray(json.loads(p.with_suffix(".points.json").read_text())["points"])
    if len(pts) != 478:
        return None
    xy = (pts[:, :2] - 400) / [scale, -scale] - center[:2]
    return xy


def register(name, d, size):
    v, f = read(d, size)
    record = stats(v, f)
    f, record["winding"] = winding(v, f)
    folder = d / f"metric{size}"
    folder.mkdir(exist_ok=True)
    p = landmarks(v, f, folder)
    if p is None:
        record.update(status="missed clay detection")
        return None, record
    src = ROOT / ".cache/take84" / name / "front.points.json"
    l = np.array(json.loads(src.read_text())["points"])[:, :2]
    l = (l - l[[468, 473]].mean(0)) * [1, -1] * 62.5 / (l[473, 0] - l[468, 0])
    # Frontal robust 2D translation and uniform scale. No pitch, no
    # anisotropic squash, no side-derived parameters or camera fit.
    idx = np.array(
        [33, 133, 362, 263, 168, 6, 1, 2, 98, 327, 61, 291, 13, 14, 152, 234, 454]
    )
    x, y = p[idx], l[idx]
    w = np.ones((len(x), 1))
    for j in range(6):
        a, b = [(v0 * w).sum(0) / w.sum() for v0 in (x, y)]
        scale = np.sum(w * (x - a) * (y - b)) / np.sum(w * (x - a) ** 2)
        shift = b - a * scale
        residual = np.linalg.norm(x * scale + shift - y, axis=1)
        w = np.minimum(1, 3 / np.maximum(residual, 0.001))[:, None]
    v *= scale
    v[:, :2] += shift
    v[:, 2] -= v[:, 2].max() - 32
    record.update(
        status="detected",
        scale=round(float(scale), 2),
        medianLandmarkMm=round(float(np.median(residual)), 3),
        bounds=np.ptp(v, axis=0).round(2).tolist(),
    )
    np.savez(folder / "registered.npz", v=v.astype("f"), f=f)
    return (v, f), record


def add_view(sheet, y, v, f):
    tri = triangles(f)
    nor = normals(v, tri)
    for i, (az, el, light) in enumerate(
        [
            (0, 0, -0.72),
            (-35, -11, 0.92),
            (68, 11, -0.36),
            (104, -7, 0.69),
            (153, 19, -1.05),
        ]
    ):
        # Centre the pivot inside the cranium so that the back stays in shot.
        pic, z = clay(v, tri, nor, az, el, light, 1.35, 310, 340, [0, 8, 65])
        sheet.paste(pic, (310 * i, y))


def compare(name, size, branches):
    start = time.monotonic()
    out = CACHE / name
    # The profiles enter after registration is complete.
    items = [("HM08 control", baseline(name), {})]
    for branch in branches:
        path = out if branch == "auto" else out / branch
        shape, report = register(name, path, size)
        items.append(("TRELLIS.2 " + branch, shape, report))
    refs = references(name)
    sheet = Image.new("RGB", (1550, 376 * len(items) + 226), "#212a34")
    draw = ImageDraw.Draw(sheet)
    for i, src in enumerate(
        [
            ROOT / ".cache/take84" / name / "front.png",
            out / "input.png",
            out / "gauge/input.png",
            refs[0][1],
            refs[1][1],
        ]
    ):
        if isinstance(src, Path) and not src.exists():
            continue
        im = Image.open(src) if isinstance(src, Path) else src
        im.thumbnail((300, 190))
        sheet.paste(im, (i * 310 + (310 - im.width) // 2, 30))
        label = [
            name.title() + "  /  source",
            "RMBG crop",
            "Fixed crop",
            "Left check",
            "Right check",
        ][i]
        draw.text((i * 310 + 12, 5), label, font_size=17, fill="white")
    result = {}
    for i, (label, shape, record) in enumerate(items):
        y = 226 + 376 * i
        if shape is None:
            draw.text((12, y + 5), label + "  /  " + record["status"], font_size=18)
        else:
            line = profile(*shape)
            err = [round(float(abs(line - truth).mean()), 3) for truth, _ in refs]
            record["profileMm"] = err
            extra = (
                ""
                if not i
                else f"    /    {record['triangles']:,} triangles     {record['components']} components     {record['boundaryEdges']:,} boundary edges"
            )
            draw.text(
                (12, y + 5),
                label + f"    /    profile {err[0]} L   {err[1]} R mm" + extra,
                fill="#efcc97",
                font_size=18,
            )
            add_view(sheet, y + 36, *shape)
        result[label] = record
    file = out / ("exterior" + str(size) + "-" + ("-".join(branches)))
    sheet.save(file.with_suffix(".jpg"), quality=95)
    result["seconds"] = round(time.monotonic() - start, 2)
    file.with_suffix(".json").write_text(json.dumps(result, indent=2))
    print(name, result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("people", nargs="+")
    p.add_argument("--size", type=int, default=512)
    p.add_argument(
        "--branches", nargs="+", choices=["auto", "gauge"], default=["auto", "gauge"]
    )
    a = p.parse_args()
    for name in a.people:
        compare(name, a.size, a.branches)
