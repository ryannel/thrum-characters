"""Neutral geometry and two separate sources of *local* surface direction."""

from pathlib import Path
from functools import lru_cache
import sys, json, cv2
import numpy as np
from scipy import sparse
from scipy.interpolate import RBFInterpolator

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "pipeline"),
    str(ROOT / "proof/90-relief"),
    str(ROOT / "proof/85-shape"),
]
import score as relief
from observe import coordinates, landmarks, STEP, OFFSET
from base import unit, ramp, catmull, normals, triangles
from conform import LID, mirror, islands
from lip_seal import margins
from raster import raster, sample, interp

CACHE = ROOT / ".cache/diff94"
DOMAIN = (1130, 850)


def grid(xyz):
    return (xyz[..., :2] * [1, -1] + OFFSET) / STEP


def subdivision(f, count):
    """Blender's one subdivision step then the Catmull-Clark limit on a closed cage."""
    m, q = catmull(count, f)
    v = q.ravel()
    nxt = np.roll(q, -1, axis=1).ravel()
    opp = np.roll(q, -2, axis=1).ravel()
    valence = np.bincount(v)[v]
    weights = np.r_[
        1 / (valence + 5), 4 / (valence * (valence + 5)), 1 / (valence * (valence + 5))
    ]
    limit = sparse.csr_matrix(
        (weights, (np.tile(v, 3), np.r_[v, nxt, opp])), shape=(m.shape[0],) * 2
    )
    op = (limit @ m).tocsr()
    if abs(np.asarray(op.sum(1)) - 1).max() > 1e-8:
        raise ValueError("Non-affine subdivision")
    return op, q


@lru_cache(maxsize=1)
def protected_scalp():
    """Same control support for every head, for all five development cuts.

    Recover the union from their actual bind triangles using unsubstituted
    Basis positions. This also covers corners on a flipped quad diagonal.
    """
    from scipy.spatial import cKDTree

    locked = []
    for n in "mara ivar orla arun ren".split():
        src = ROOT / ".cache/groom93" / n
        data = np.load(ROOT / ".cache/light87" / n / "body.npz")
        op, _ = subdivision(data["f"], len(data["v"]))
        tree = cKDTree(op @ (data["v"] * 1000))
        # 93 caches the actual bind vertices for lookup. Require the exact
        # geometry receipt matched by the 93 tool, not a nearest posed frame.
        import hashlib

        def digest(path):
            with path.open("rb") as f:
                return hashlib.file_digest(f, "sha256").hexdigest()

        stamp = digest(ROOT / ".cache/speech92" / n / "roundtrip.glb") + digest(
            ROOT / "proof/93-groom/poses.mjs"
        )
        bind = np.load(src / ("poses-" + stamp[-10:] + ".npz"))
        if str(bind["source"]) != stamp:
            raise ValueError(f"{n} stale scalp chart")
        for folder in (src, src / "swap"):
            touched = np.unique(np.load(folder / "guides.npz")["faces"])
            distance, idx = tree.query(bind["v"][touched])
            if distance.max() > 0.08:
                raise ValueError(f"{n} scalp correspondence failed {distance.max()}")
            locked.append(idx)
    return np.unique(np.concatenate(locked))


def mobility(v, f, op, protect=True):
    """Lock the coefficient support of lip contact and lid tracks, on both sides."""
    pieces, _, idx = islands()
    if not np.array_equal(f, pieces):
        raise ValueError("Wrong authored topology")
    api = np.zeros(len(v))
    api[np.unique(f[idx == 0])] = 1
    x, y, z = v.T
    eyes = np.hypot((abs(x) - 31.25) / 18, y / 8.5)
    lips = np.hypot(x / 25, (y - v[474, 1]) / 8)
    api *= ramp(0.82, 1.52, eyes) * ramp(0.72, 1.48, lips)
    api *= (
        ramp(74, 49, abs(x)) * ramp(-112, -78, y) * ramp(84, 58, y) * ramp(-58, -17, z)
    )
    paths = margins(np.arange(len(v)), f, False)
    critical = np.unique(np.r_[LID, mirror()[LID], *paths])
    if protect:
        critical = np.union1d(critical, protected_scalp())
    api[np.unique(op[critical].indices)] = 0
    return api, critical


def maps(v, f):
    """Fixed frontal grid of the actual surface. Keep directions in world coordinates."""
    tri = triangles(f)
    h, b, z = raster(np.c_[grid(v), v[:, 2]], tri, DOMAIN[1], DOMAIN[0])
    active = h >= 0
    normal = np.zeros((*DOMAIN, 3), "f")
    normal[active] = unit(interp(normals(v, f), tri, h[active], b[active]))
    return normal, z


def front(name):
    """Read only study 90's registered frontal observations for the image-based branch."""
    data = np.load(relief.CACHE / name / "relief.npz")
    normal = data["normal"]
    return normal, data["mask"] * ramp(0.22, 0.62, normal[..., 2])


def trellis(name, branch="auto"):
    """Register a generated clay surface to the portrait before measuring slopes."""
    src = (
        ROOT
        / ".cache/trellis91"
        / name
        / ("" if branch == "auto" else branch)
        / "metric512"
    )
    mesh = np.load(src / "registered.npz")
    v, f = mesh["v"], mesh["f"]
    # Recover the orthographic coordinates used for the frontal detector on the saved clay.
    q = np.asarray(json.loads((src / "clay.points.json").read_text())["points"])[:, :2]
    q = (q - 400) * np.ptp(v, axis=0).max() / [720, -720] + (v.min(0) + v.max(0))[
        :2
    ] * 0.5
    p = coordinates(landmarks(ROOT / ".cache/take84" / name), 62.5)[0]
    # The clay detector can put "pupils" anywhere on a blank eyeball. Exclude them.
    indices = np.arange(0, 468, 3)
    warp = RBFInterpolator(p[indices], q[indices] - p[indices], smoothing=105)
    x, y = np.meshgrid(np.linspace(-85, 85, 86), np.linspace(100, -126, 114))
    coarse = warp(np.c_[x.ravel(), y.ravel()]).reshape(*x.shape, 2)
    j, i = np.indices(DOMAIN, dtype="f")
    shift = cv2.remap(
        coarse,
        i * STEP / 2,
        j * STEP / 2,
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    # Use the first intersection. The raw triangle normals are not a reliable signal.
    fg, _, z = raster(np.c_[grid(v), v[:, 2]], f, DOMAIN[1], DOMAIN[0])
    valid = (fg >= 0) & (z > -70)
    uv = (np.stack([i, j], axis=-1) + shift * [1 / STEP, -1 / STEP]).astype("f")

    def remap(a):
        return cv2.remap(a.astype("f"), uv, None, cv2.INTER_LINEAR)

    def blur(a):
        return cv2.GaussianBlur(a, (0, 0), 1.18 / STEP)

    support = blur(remap(valid))
    depth = blur(remap(np.where(valid, z, 0))) / np.maximum(0.005, support)
    dy, dx = np.gradient(depth, STEP)
    normal = unit(np.stack([-dx, dy, np.ones_like(dy)], axis=2))
    weight = ramp(0.90, 0.995, support) * ramp(0.24, 0.57, normal[..., 2])
    return normal, weight


def edge_targets(xyz, normal, z, faces, guide, confidence):
    """Gather normal observations at the midpoints of visible front-facing spans."""
    a, b = np.sort(np.stack([faces, np.roll(faces, 1, 1)], axis=-1).reshape(-1, 2), 1).T
    pair = np.unique(a.astype(np.int64) * len(xyz) + b)
    a, b = pair // len(xyz), pair % len(xyz)
    mid = (xyz[a] + xyz[b]) * 0.5
    x, y, d = mid.T
    active = (abs(x) < 75) & (y > -108) & (y < 87) & (d > -56)
    a, b, mid = a[active], b[active], mid[active]
    uv = grid(mid)
    visible = ramp(2.1, 0.38, abs(sample(z, uv) - mid[:, 2]))
    visible *= ramp(0.24, 0.55, sample(normal, uv)[:, 2])
    target = unit(sample(guide, uv))
    w = visible * sample(confidence, uv)
    edge = xyz[b] - xyz[a]
    length = np.linalg.norm(edge, axis=1)
    use = (w > 0.016) & (length > 0.10) & (target[:, 2] > 0.18)
    return a[use], b[use], target[use], w[use]
