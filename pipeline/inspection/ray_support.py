"""Test multi-view support along camera rays, without solving for the sculpt.

The observed map contains only visible material and tentative instance IDs.
A matching instance and front-facing normal are necessary evidence, never a
guarantee of visibility. Occlusion needs a separate depth or mesh control.
"""

from dataclasses import dataclass
import numpy as np
from harness.stage import apply, invert


def unit(vectors):
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norm > 1.0e-7, norm, np.nan)


@dataclass(frozen=True)
class Observation:
    affine: np.ndarray  # local pixel centre to camera sensor
    mask: np.ndarray  # measured material
    ids: np.ndarray  # signed instance ID, zero unknown
    void: np.ndarray  # incompatible visible material, conservative proxy
    normal: np.ndarray  # two repeated directions, in camera coordinates

    def __post_init__(self):
        if (
            self.affine.shape != (2, 3)
            or not np.isfinite(self.affine).all()
            or np.linalg.det(self.affine[:, :2]) <= 1.0e-6
            or self.mask.ndim != 2
            or min(self.mask.shape) < 1
            or self.mask.shape != self.ids.shape
            or self.void.shape != self.mask.shape
            or self.ids.dtype.kind not in "iu"
            or self.void.dtype != bool
            or self.mask.dtype != bool
            or self.normal.shape != (2, *self.mask.shape, 3)
            or self.normal.dtype.kind != "f"
            or (self.void & self.mask).any()
        ):
            raise ValueError("Check affine, two directions and material maps")

    def selection(self, stride):
        if not isinstance(stride, int) or stride < 1:
            raise ValueError("Choose positive sampling stride")
        y, x = np.nonzero(
            self.mask[::stride, ::stride] & (self.ids[::stride, ::stride] != 0)
        )
        return x * stride, y * stride


@dataclass(frozen=True)
class Trace:
    origin: str
    others: tuple
    local: np.ndarray
    pixels: np.ndarray
    labels: np.ndarray
    normals: np.ndarray
    z: np.ndarray
    material: np.ndarray
    same: np.ndarray
    cosine: np.ndarray
    space: np.ndarray
    allowed: np.ndarray

    def support(self, degrees=12.0, references=2):
        if not 0 < degrees <= 90 or not 1 <= references <= len(self.others):
            raise ValueError("Check direction and support")
        cos = np.cos(np.deg2rad(degrees))
        hits = self.cosine > cos
        supported = self.allowed & (hits.sum(0) >= references)
        # Compare modes only where enough different views agreed. A weak
        # direction in another bearing can contribute but cannot qualify one.
        merit = np.exp(80.0 * (self.cosine - 1.0)).sum(0)
        return supported, merit, hits

    def geometric(self, *, identities=True, references=2):
        """A comparator without normals. Use the middle of the longest
        connected interval at maximum camera support. Ties use lower depth.
        """
        if not 1 <= references <= len(self.others):
            raise ValueError("Check support")
        votes = (self.same if identities else self.material).sum(0)
        valid = self.allowed & (votes >= references)
        best = np.where(valid, votes, 0).max(1)
        peak = valid & (votes == best[:, None])
        value = np.full(len(peak), np.nan)
        for i in np.flatnonzero(best):
            change = np.diff(np.r_[False, peak[i], False].astype("b"))
            start = np.flatnonzero(change == 1)
            stop = np.flatnonzero(change == -1) - 1
            j = np.argmax(stop - start)
            value[i] = self.z[(start[j] + stop[j]) // 2]
        return value

    def choose(self, degrees=12.0, references=2):
        supported, merit, hits = self.support(degrees, references)
        usable = supported.any(1)
        ix = np.arange(len(usable))
        peak = np.argmax(np.where(supported, merit, -np.inf), axis=1)
        first = supported.argmax(1)
        last = len(self.z) - 1 - supported[:, ::-1].argmax(1)
        mid = np.rint(0.5 * (first + last)).astype(int)
        # Gaps matter: the middle of a segment may not be a valid choice.
        runs = supported[:, 0].astype(int) + (
            (~supported[:, :-1]) & supported[:, 1:]
        ).sum(1)
        return Pick(
            usable,
            np.where(usable, self.z[peak], np.nan),
            np.where(usable, self.z[last] - self.z[first], np.nan),
            np.where(usable, self.z[mid], np.nan),
            supported[ix, mid],
            runs,
            hits[:, ix, peak].T & usable[:, None],
        )


@dataclass(frozen=True)
class Pick:
    valid: np.ndarray
    depth: np.ndarray
    span: np.ndarray
    midpoint: np.ndarray
    mid_supported: np.ndarray
    segments: np.ndarray
    supporting: np.ndarray


def toward(cam, world):
    # Also valid for the parallel projection limit.
    return unit(cam.R[2] - cam.inverse * (world - cam.origin))


def trace(
    origin, bank, cameras, pivot, *, step=0.20, stride=4, extent=40.0, radius=42.0
):
    """Report support as a function of distance, independently of any truth map."""
    if (
        origin not in bank
        or len(bank) < 2
        or not set(bank) <= set(cameras)
        or np.shape(pivot) != (3,)
        or not np.isfinite(pivot).all()
        or not 0 < step <= extent
        or not 0 < radius < 1.0e5
        or not np.isfinite(extent)
        or extent / step > 1500
    ):
        raise ValueError("Check ray sampling and bearings")
    frame = bank[origin]
    x, y = frame.selection(stride)
    local = np.c_[x, y]
    pixels = apply(frame.affine, local)
    labels = frame.ids[y, x]
    cam = cameras[origin]
    normals = unit(frame.normal[:, y, x] @ cam.R)
    n = int(np.floor(extent / step + 1.0e-8))
    z = cam.project(np.asarray(pivot))[2] + np.arange(-n, n + 1) * step
    if np.any(1.0 - cam.inverse * z <= 0):
        raise ValueError("Samples behind source camera")
    grid = np.empty((len(x), len(z), 3), float)
    grid[:, :, :2] = pixels[:, None]
    grid[:, :, 2] = z
    world = cam.back(grid)
    eye = toward(cam, world)
    others = tuple(k for k in bank if k != origin)
    shape = (len(others), len(x), len(z))
    material = np.zeros(shape, bool)
    same = np.zeros(shape, bool)
    space = np.zeros(shape, bool)
    cosine = np.full(shape, -1.0, np.float32)
    for i, k in enumerate(others):
        view, c = bank[k], cameras[k]
        with np.errstate(divide="ignore", invalid="ignore"):
            q = c.project(world)
            xy = apply(invert(view.affine), q[..., :2])
        h, w = view.mask.shape
        ok = ((1.0 - q[..., 2] * c.inverse) > 0) & np.isfinite(xy).all(2)
        xy = np.where(ok[..., None], xy, -1.0)
        ix, iy = np.rint(xy).transpose(2, 0, 1)
        ok &= (ix >= 0) & (iy >= 0) & (ix < w) & (iy < h)
        ix, iy = ix.clip(0, w - 1).astype(int), iy.clip(0, h - 1).astype(int)
        material[i] = ok & view.mask[iy, ix]
        space[i] = ok & view.void[iy, ix]
        same[i] = material[i] & (view.ids[iy, ix] == labels[:, None])
        # Only gather normals at pixels with an actual instance match.
        a, b = np.nonzero(same[i])
        if not len(a):
            continue
        r = unit(view.normal[:, iy[a, b], ix[a, b]] @ c.R)
        s = normals[:, a]
        front = (
            ((r * eye[a, b]).sum(-1) > 0.05)
            & ((s * toward(c, world[a, b])).sum(-1) > 0.05)
            & ((s * eye[a, b]).sum(-1) > 0.05)
            & ((r * toward(c, world[a, b])).sum(-1) > 0.05)
        )
        agreement = (r * s).sum(-1).min(0)
        cosine[i, a, b] = np.where(front.all(0), np.clip(agreement, -1.0, 1.0), -1.0)
    allowed = (np.linalg.norm(world - pivot, axis=2) < radius) & ~space.any(0)
    return Trace(
        origin,
        others,
        local,
        pixels,
        labels,
        normals,
        z,
        material,
        same,
        cosine,
        space,
        allowed,
    )
