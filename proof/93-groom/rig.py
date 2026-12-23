"""Recover a reusable scalp map on the *exported* continuous HM08 body."""

from pathlib import Path
import sys, subprocess, hashlib, json
from functools import lru_cache
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from base import unit, catmull, normals
from anatomy import head_topology
from exported import parse

CACHE = ROOT / ".cache/groom93"
SPEECH = ROOT / ".cache/speech92"
DEV = "mara ivar orla arun ren".split()
FIT = np.array(
    [
        0,
        0.31,
        0.59,
        0.86,
        1.08,
        1.48,
        1.83,
        2.1,
        2.42,
        2.72,
        3.04,
        3.3,
        3.69,
        4.0,
        4.38,
        4.84,
        5.27,
        5.83,
        6.42,
        6.99,
    ]
)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pose(file, times, objects=("Body", "Suit"), clip="Approach"):
    b = subprocess.check_output(
        [
            "node",
            str(Path(__file__).with_name("poses.mjs")),
            str(file),
            clip,
            ",".join(objects),
            *map(str, times),
        ]
    )
    pos = 0

    def read(count, dtype="i"):
        nonlocal pos
        ret = np.frombuffer(b, dtype, count=count, offset=pos)
        pos += 4 * count
        return ret

    base = []
    for obj in objects:
        count, length = read(2)
        f = read(length).reshape(-1, 3)
        v = read(count * 3, "f").reshape(-1, 3)
        base.append((v * 1000, f))
    frames = [[read(len(v) * 3, "f").reshape(-1, 3) for v, _ in base] for t in times]
    if pos != len(b):
        raise ValueError("Malformed geometry stream")
    return base, frames


def binding_body(name):
    out = CACHE / name
    out.mkdir(exist_ok=True, parents=True)
    source = SPEECH / name / "roundtrip.glb"
    stamp = digest(source) + digest(Path(__file__).with_name("poses.mjs"))
    file = out / ("poses-" + stamp[-10:] + ".npz")
    if file.exists():
        a = np.load(file)
        if str(a["source"]) != stamp or not np.array_equal(a["times"], FIT):
            raise ValueError("Changed source or pose convention")
        return dict(a)
    ((v, f), (s, g)), frames = pose(source, FIT)
    body, suit = [np.stack(p) for p in zip(*frames)]
    # Reduce to the head, neck and moving upper garment.
    q = np.load(ROOT / ".cache/light87" / name / "body.npz")
    mesh = q["v"] * 1000
    eye = mesh[[6785, 6828]].mean(0) * [0, 1, 1]
    result = dict(
        source=stamp, times=FIT, v=v, skin=body, coat=suit, f=f, g=g, cage=mesh, eye=eye
    )
    np.savez(file, **result)
    return result


@lru_cache(maxsize=1)
def scalp():
    # Build exactly the same correspondence as the split UVs on the
    # original portrait. Blender evaluates one step at its limit surface.
    idx, q, uv, t = head_topology()
    sub, quad = catmull(len(idx), q)
    _, tv = catmull(len(uv), t, False)
    split, rev = np.unique(
        np.stack((quad.ravel(), tv.ravel()), 1), axis=0, return_inverse=True
    )
    split = split[:, 0]
    v = quad.ravel()
    e = np.roll(quad, -1, 1).ravel()
    d = np.roll(quad, -2, 1).ravel()
    valence = np.bincount(v)[v]
    a = sparse.csr_matrix(
        (
            np.r_[
                1 / (valence + 5),
                4 / (valence * (valence + 5)),
                1 / (valence * (valence + 5)),
            ],
            (np.tile(v, 3), np.r_[v, e, d]),
        ),
        shape=(sub.shape[0],) * 2,
    )
    from base import triangles

    return idx, (a @ sub)[split], triangles(rev.reshape(-1, 4))


def chart(path, src, weights):
    """Reconstruct any subsequent edge splits through their UV parametrisation."""
    from hair_anatomy import attribute, markers

    uv = attribute(path, "Face", "TEXCOORD_0", 2).astype(float)
    ref = markers(True)[0]
    if abs(uv[: len(ref)] - ref).max() > 1e-6:
        raise ValueError("Incompatible scalp chart")
    query = (uv[src] * weights[..., None]).sum(1)
    tri = scalp()[2]
    points = uv[tri]
    indices = cKDTree(points.mean(1)).query(query, k=48)[1]
    a, b, c = np.moveaxis(points[indices], 2, 0)
    mat = np.stack((b - a, c - a), axis=-1)
    coords = np.linalg.solve(mat, (query[:, None] - a)[..., None])[..., 0]
    bary = np.concatenate((1 - coords.sum(2, keepdims=True), coords), axis=-1)
    j = np.arange(len(query)), bary.min(2).argmax(1)
    if bary[j].min() < -0.0001:
        raise ValueError("Guide outside UV domain")
    return tri[indices[j]], bary[j]


def source(style):
    group = ROOT / "exports" / style
    h = group / "hair"
    info = json.loads((h / "hair.json").read_text())
    for k in ("master.npz", "fibres.png"):
        if digest(h / k) != info["files"][k]:
            raise ValueError("Groom was edited")
    g = dict(np.load(h / "master.npz"))
    v, f, _ = dict(parse(group / "face.glb", ("Face",), neutral=True))["Face"]
    v = (v - info["eyeMeters"]) * 1000
    tri = f[g["triangle"]].astype(int)
    roots = (v[tri] * g["bary"][..., None]).sum(1)
    if np.max(np.linalg.norm(roots - g["points"][:, 0], axis=1)) > 0.002:
        raise ValueError("Incorrect scalp binding")
    tri, g["bary"] = chart(group / "face.glb", tri, g["bary"])
    return g, tri, info


def anchors(data, tri, bary, skin=None):
    ix, stencil, _ = scalp()
    pred = (stencil @ data["cage"][ix])[tri]
    miss, indices = cKDTree(data["v"]).query(pred)
    if miss.max() > 0.08:
        raise ValueError(
            f"Head stencil mismatch {np.percentile(miss, [50, 95, 99, 100])}"
        )
    # Blender may split diagonals differently. Project the interpolated points
    # onto the actual triangulation before recording final barycentric weights.
    from hair_segments import Surface

    face = data["f"]
    if skin is None:
        skin = data["skin"][0]
    vertices = skin[indices]
    aim = (vertices * bary[..., None]).sum(1)
    raw_n = unit(
        np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    )
    surface = Surface(skin, face)
    ids, frac = surface.test(aim + raw_n * 2, aim - raw_n * 2)
    if (ids < 0).any():
        raise ValueError(f"{sum(ids < 0)} missing roots")
    root = aim + raw_n * (2 - 4 * frac[:, None])
    touch = face[ids]
    a, b, c = skin[touch].transpose(1, 0, 2).astype(float)
    mat = np.stack((b - a, c - a, np.cross(b - a, c - a)), 2)
    xy = np.linalg.solve(mat, (root - a)[..., None])[:, :2, 0]
    coord = np.c_[1 - xy.sum(1), xy]
    exact = (skin[touch] * coord[..., None]).sum(1)
    if coord.min() < -0.0003 or abs(root - exact).max() > 0.01:
        raise ValueError("Off surface")
    motion = np.einsum("tijk,ij->tik", data["skin"][:, touch], coord)
    normal = unit((normals(skin, face)[touch] * coord[..., None]).sum(1))
    return (
        exact,
        normal,
        touch,
        coord,
        dict(
            correspondence=float(miss.max()),
            reprojection=float(np.max(np.linalg.norm(exact - aim, axis=1))),
            skinTravel=float(np.max(np.linalg.norm(motion - exact, axis=2))),
        ),
    )


if __name__ == "__main__":
    for n in sys.argv[1:]:
        data = binding_body(n)
        g, tri, info = source(n)
        root, nor, faces, weights, metrics = anchors(data, tri, g["bary"])
        print(
            n,
            metrics,
            np.percentile(
                np.linalg.norm(root - data["eye"] - g["points"][:, 0], axis=1),
                [0, 50, 100],
            ),
            flush=True,
        )
