"""One rigid dental arch from trusted enamel borders in locked cameras.

All input vertices are in millimetres in a common skull frame. The unknowns
are one translation and a pitch about the transverse axis. This estimator
does not hallucinate tooth shapes or assign positions to hidden crowns.
"""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import cv2
from raster import raster


@dataclass(frozen=True)
class Border:
    shot: object
    core: np.ndarray
    visible: np.ndarray
    possible: np.ndarray
    aperture: np.ndarray

    def __post_init__(self):
        s = self.shot
        if s.split != "fit" or not all(
            a.shape == s.plane.size[::-1] and a.dtype == bool
            for a in (self.core, self.visible, self.possible, self.aperture)
        ):
            raise ValueError("Check calibration or split")
        if (
            np.any(self.core & ~self.visible)
            or np.any(self.visible & ~self.possible)
            or not self.core.any()
            or not self.aperture.any()
        ):
            raise ValueError("Check border labels")


def placement(p, pivot, theta):
    if (
        np.shape(theta) != (4,)
        or np.shape(pivot) != (3,)
        or not np.isfinite(theta).all()
        or not np.isfinite(pivot).all()
    ):
        raise ValueError("Check dental frame")
    R = Rotation.from_rotvec([theta[3], 0.0, 0.0]).as_matrix()
    return (p - pivot) @ R.T + pivot + theta[:3]


def edge(a):
    return a & (cv2.erode(a.astype("B"), np.ones((3, 3), "B")) == 0)


def matches(obs, original, t, p):
    cam = obs.shot.camera
    plane = obs.shot.plane
    step = plane.step
    hit, b, _ = raster(plane.clip(cam.project(p)), t, *plane.size)
    front = hit >= 0
    y, x = np.where(edge(front))
    if not len(y):
        raise ValueError("Arch outside crop")
    free = obs.aperture & ~obs.possible
    # Teeth behind lips can be anywhere. Only match the visible edge if
    # it adjoins an open space, or if it misses the projected arch.
    radius = max(1, round(0.96 / step))
    open_edge = cv2.dilate(free.astype("B"), np.ones((2 * radius + 1,) * 2, "B")) > 0
    loc = (edge(obs.visible) & (open_edge | ~front)) | (edge(obs.core) & ~front)
    i, j = np.where(loc)
    dist, m = cKDTree(np.c_[y, x]).query(np.c_[i, j])
    r, s = y[m], x[m]
    error = np.c_[j - s, i - r] * step
    weight = np.where(open_edge[i, j], 1.0, 0.75) * np.clip(
        1.0 - dist * step / 9.0, 0.0, 1.0
    )
    bary = np.c_[1.0 - b[r, s].sum(-1), b[r, s]]
    point = np.einsum("ni,nij->nj", bary, original[t[hit[r, s]]])
    return point, error, weight


def estimate(observations, v, t, pivot, *, cycles=15, strength=1.44):
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or not np.isfinite(v).all()
        or t.ndim != 2
        or t.shape[1] != 3
        or t.dtype.kind not in "ui"
        or not len(t)
        or t.min() < 0
        or t.max() >= len(v)
        or not 1 <= cycles <= 50
        or not 0 < strength < 100
    ):
        raise ValueError("Check geometry or prior")

    def check(obs):
        cameras = {x.shot.bearing for x in obs}
        actions = {x.shot.action for x in obs}
        if (
            len(cameras) < 2
            or len(actions) < 2
            or not ({"left", "right"} & cameras)
            or cameras <= {"left", "right"}
        ):
            raise ValueError("Need several expressions, a profile and a non-profile")

    check(observations)
    theta = np.zeros(4)
    prior = np.array([0.6, 1.25, 1.2, 0.047])
    log = []
    for cycle in range(cycles):
        used = []
        terms = []
        world = placement(v, pivot, theta)
        for o in observations:
            p, d, w = matches(o, v, t, world)
            if np.count_nonzero(w) < 5:
                continue
            q = placement(p, pivot, theta)
            J = o.shot.camera.differential(q) * o.shot.plane.pitch
            diff = np.stack(
                [
                    (placement(p, pivot, theta + e * 1.0e-5) - q) / 1.0e-5
                    for e in np.eye(4)
                ],
                -1,
            )
            M = J @ diff
            terms.append((M, d, np.sqrt(w[:, None] * o.shot.plane.step / 2.5)))
            used.append(o)
        check(used)
        A = np.concatenate([q * w[..., None] for q, _, w in terms]).reshape(-1, 4)
        y = np.concatenate([d * w for _, d, w in terms]).ravel()
        if np.linalg.matrix_rank(A) < 4:
            raise ValueError("Unobservable dental frame")
        res = least_squares(
            lambda x: np.r_[A @ (x - theta) - y, (strength * x / prior) * 2.5],
            theta,
            bounds=(-prior * 2, prior * 2),
            loss="soft_l1",
            f_scale=0.48,
        )
        if not res.success:
            raise ValueError("No fit")
        theta += 0.84 * (res.x - theta)
        log.append(
            dict(
                theta=theta.tolist(),
                rows=len(y),
                frames=len(used),
                weighted_norm=float(np.linalg.norm(y)),
            )
        )
    return theta, log
