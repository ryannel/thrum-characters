"""Surface Gaussian ablation. Equal texture and geometry for all renderers."""

from pathlib import Path
import ctypes, sys, time, json
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from base import unit, normals, catmull, triangles, obj, T
from conform import islands
from raster import read, raster, interp, sample
from native_build import shared_object
from take import face

CACHE = ROOT / ".cache/splats86"
lib = shared_object(
    Path(__file__).with_name("splat.cpp"),
    CACHE / "splat.so",
    ["-std=c++17", "-O3", "-shared", "-fPIC"],
    stdlib=True,
)
draw = ctypes.CDLL(str(lib)).draw
draw.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
]
draw.restype = None
SIZE = 384
BG = np.array([0.018, 0.025, 0.033])


def transform(v, yaw, pitch):
    return (v + [0, 11, 26]) @ Rotation.from_euler(
        "yx", [yaw, pitch], degrees=True
    ).as_matrix().T


def screen(v):
    return v * [1.77, -1.77, 1] + [192, 192, 0]


def illuminate(rgb, n, light):
    key = np.maximum(0, n @ unit(np.array([light, 0.47, 0.68])))
    rim = np.maximum(0, n @ unit(np.array([-light, 0.2, -0.54])))
    return (rgb / 255.0) ** 2.2 * (0.33 + key[:, None] * 1.16 + rim[:, None] * 0.61)


def encode(x):
    return Image.fromarray((np.clip(x, 0, 1) ** (1 / 2.2) * 255).astype("uint8"))


def mesh(v, f, uv, ft, tex, light):
    hit, b, _ = raster(screen(v), f, SIZE)
    m = hit >= 0
    n = unit(interp(normals(v, f), f, hit[m], b[m]))
    rgb = sample(tex, interp(uv, ft, hit[m], b[m]))
    out = np.broadcast_to(BG, (*m.shape, 3)).copy()
    out[m] = illuminate(rgb, n, light)
    return out, m


def bind(uv, ft, tex, pitch=2):
    # One centre per covered texel grid cell. Barycentric anchors carry
    # position, colour and two local footprint derivatives through animation.
    hit, b, _ = raster(np.c_[uv / pitch, np.zeros(len(uv))], ft, tex.shape[1] // pitch)
    m = hit >= 0
    tri = hit[m]
    rgb = sample(tex, interp(uv, ft, tri, b[m]))
    jac = (uv[ft[:, 1:]] - uv[ft[:, :1]]) / pitch
    return tri, b[m], rgb, np.linalg.pinv(jac)


def gauss(v, f, bind, light, oriented):
    tri, b, rgb, jac = bind
    n = unit(interp(normals(v, f), f, tri, b))
    p = screen(v)
    xyz = interp(p, f, tri, b)
    cols = illuminate(rgb, n, light)
    d = (jac @ (p[f[:, 1:]] - p[f[:, :1]]))[tri, :, :2] * 0.73
    if not oriented:
        width = np.sqrt(np.abs(np.linalg.det(d)))
        d = width[:, None, None] * np.eye(2)
    order = np.argsort(-xyz[:, 2], kind="stable")
    data = np.c_[xyz[:, :2], d.reshape(-1, 4), cols, np.full(len(tri), 0.94)]
    data = np.ascontiguousarray(data[order], "f")
    rgba = np.zeros((SIZE, SIZE, 4), "f")
    draw(data.ctypes.data, len(data), SIZE, SIZE, rgba.ctypes.data)
    return rgba[:, :, :3] + (1 - rgba[:, :, 3:]) * BG, rgba[:, :, 3]


def experiment(name):
    start = time.monotonic()
    out = CACHE / name
    out.mkdir(exist_ok=True, parents=True)
    source = ROOT / ".cache/take84" / name
    data = np.load(source / "body.npz")
    uv = obj(T / "base.obj")[1]
    f, ft, tag = islands()
    keep = np.isin(tag, [0, 1, 3, 6])
    ids, q = np.unique(f[keep], return_inverse=True)
    s, q = catmull(len(ids), q.reshape(-1, 4))
    u, qt = catmull(len(uv), ft[keep], False)
    f, ft = triangles(q), triangles(qt)
    tex = read(source / "skin.png")
    uv = (u @ uv) * [2048, -2048] + [0, 2048]
    bind_data = bind(uv, ft, tex)
    # This compact companion records only the attachment. No learned opacity.
    np.savez_compressed(
        out / "anchors.npz",
        face=bind_data[0].astype("i"),
        bary=bind_data[1].astype("f"),
    )
    board = Image.new("RGB", (SIZE * 3, SIZE * 3 + 40), "#232b33")
    labels = ImageDraw.Draw(board)
    for i, desc in enumerate(("Triangles", "Circular splats", "Tangent splats")):
        labels.text((SIZE * i + 16, 10), desc, fill="#edcf96", font_size=17)
    errors = []
    for i, (t, yaw, pitch, light) in enumerate(
        [(6.95, 16, -7, -0.85), (5.27, -57, 8, 0.95), (4.01, 79, -10, 0.4)]
    ):
        pos = data["v"] + sum(w * data[k] for k, w in face(t).items())
        pos = pos * 1000
        pos -= np.r_[0.0, (data["v"][[6785, 6828], 1:] * 1000).mean(0)]
        p = transform(s @ pos[ids], yaw, pitch)
        ref, mask = mesh(p, f, uv, ft, tex, light)
        board.paste(encode(ref), (0, 40 + i * SIZE))
        row = []
        for j in (0, 1):
            pred, a = gauss(p, f, bind_data, light, j)
            row.append(
                dict(
                    coverage=float((a[mask] > 0.95).mean()),
                    mae=float(abs(pred[mask] - ref[mask]).mean()),
                    spill=int(((a > 0.5) & ~mask).sum()),
                )
            )
            board.paste(encode(pred), ((1 + j) * SIZE, 40 + i * SIZE))
        errors.append(row)
    result = dict(
        count=len(bind_data[0]),
        errors=errors,
        seconds=round(time.monotonic() - start, 2),
    )
    board.save(out / "comparison.jpg", quality=95)
    (out / "stats.json").write_text(json.dumps(result, indent=2))
    print(name, result["count"], result["seconds"], flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        experiment(name)
