"""Same-view local sensors on cropped native windows, in the subject camera frame."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.ndimage import binary_fill_holes
from base import unit
import cv2
from harness.orbit import Camera, rotate, features, edges_xy
from harness.surface import Sensor

from scipy import sparse
from harness.surface import adjacency, surface_spacing, linear, dot
from base import triangles, normals
from raster import interp


def crop_transform(camera, box, source_size, resolution):
    box = np.asarray(box)
    scale = np.array(resolution) / (box[2:] - box[:2])
    gain = scale * np.asarray(source_size) / np.asarray(camera.size)
    if np.ptp(gain) > 0.004 * np.mean(gain):
        raise ValueError("Anisotropic crop")
    centre = (np.asarray(camera.centre) + 0.5) * gain - box[:2] * scale - 0.5
    return centre, camera.pitch / np.mean(gain)


def mask(rgb, fill=False):
    a = rgb.astype("i2")
    warm = (a[:, :, 0] - a[:, :, 2] > 18) & (a[:, :, 0] - a[:, :, 1] > 6)
    count, label, stats, _ = cv2.connectedComponentsWithStats(warm.astype("u1"))
    keep = stats[:, 4] >= 360
    keep[0] = False
    m = keep[label]
    if not m.any():
        raise ValueError("No visible foreground")
    if fill:
        return binary_fill_holes(m)
    _, label, stats, _ = cv2.connectedComponentsWithStats(
        (~m).astype("u1"), connectivity=4
    )
    small = stats[:, 4] < 230
    small[0] = False
    return m | small[label]


def smooth(a, sig):
    return cv2.GaussianBlur(a.astype("f"), (0, 0), sig)


class Window(Camera):
    def __init__(self, parent, record, fill=False):
        self.name = parent.name
        self.height = parent.height
        self.yaw = parent.yaw
        self.mask = mask(record["rgb"], fill)
        self.size = self.mask.shape[::-1]
        self.centre, self.pitch = crop_transform(
            parent, record["box"], record["size"], self.size
        )
        self.xy, self.normal = edges_xy(self.mask, self)
        self.tree = cKDTree(features(self.xy, self.normal))


def patch(parent, c, record, fill=False):
    view = Window(parent, record, fill)
    n = unit(record["normal"])
    z = record["z"].astype("f")
    ok = view.mask & np.isfinite(z) & (z > 0) & (n[:, :, 2] > 0.055)
    if not np.any(ok):
        raise ValueError("Empty window")
    middle = np.median(z[ok])
    ok &= abs(z - middle) < 0.6
    support = smooth(ok, 1.35)
    n = unit(smooth(n * ok[:, :, None], 1.3))
    strength = smooth(ok, 3.8)
    d = smooth(np.where(ok, middle - z, 0), 3.8) / np.maximum(0.05, strength)
    return Sensor(
        view,
        c.copy(),
        dict(
            normal=n,
            depth=d,
            valid=(support > 0.985) & (strength > 0.89),
            exclude=np.zeros_like(ok),
        ),
    )


def around(cam, centre, change, height):
    """Pose correction around a world-space anchor, with residual image translation and log scale.

    The output camera acts on vertices translated by the returned world displacement.
    """
    R = rotate(cam[None])[0]
    Q = Rotation.from_rotvec(change[2:5]).as_matrix()
    scale = np.exp(change[5])
    xyz = centre - [0, height / 2, 0]
    M = Q @ R
    z = R @ xyz
    move = z - M @ xyz
    r = Rotation.from_matrix(M).as_euler("ZXY", degrees=True)
    a = np.array([*cam[:2], cam[2], -r[2], r[1], r[0], cam[6]])
    a[:2] += change[:2] + (1 - scale) * cam[2] * z[:2] / (1 - cam[6] * z[2])
    a[2] *= scale
    return a, move @ M


def subset(q, support, dilate=1):
    active = np.asarray(support, dtype=bool).copy()
    for _ in range(dilate):
        active[q[active[q].any(1)].ravel()] = True
    idx, faces = np.unique(q[active[q].any(1)], return_inverse=True)
    return idx, faces.reshape(-1, q.shape[1])


def surface_frame(v, u, q):
    """Vertex rotations from differential correspondences. Keep reflections out."""
    a, b, d = adjacency(q, len(v))
    edge = d @ v
    shift = d @ u
    g = np.linalg.norm(edge, axis=1)
    w = 1.0 / np.maximum(1.0e-10, g**2)
    cov = (
        abs(d).T
        @ (edge[:, :, None] * shift[:, None, :] * w[:, None, None]).reshape(-1, 9)
    ).reshape(-1, 3, 3)
    cov += normals(v, q)[:, :, None] * normals(u, q)[:, None, :]
    U, s, V = np.linalg.svd(cov)
    U[:, :, -1] *= np.sign(np.linalg.det(U @ V))[:, None]
    return U @ V


def track(sensor, v, q, free, offset, steps=6, radius=0.027, kappa=0.15):
    """Recover a smooth, view-local pose field from projected contour flow.

    This field is for sampling only. It never directly edits the neutral mesh.
    """
    ob = sensor.view
    c = sensor.cam
    R = rotate(c[None])[0]
    f = triangles(q)
    _, _, D = adjacency(q, len(v))
    h = surface_spacing(D, v)
    L = D.T @ D
    reg = L + 0.7 * L.T @ L + sparse.diags(h / radius**2 + 4 * (1 - free) ** 2)
    mat = sparse.block_diag([reg, reg], format="csr")
    gain = (1.0 - c[6] * ((v + offset - [0, ob.height / 2, 0]) @ R[2])) / c[2]

    def delta(screen):
        return offset + gain[:, None] * (screen @ R[:2])

    field = np.zeros((len(v), 2))
    report = []
    for i in range(steps):
        tri, bc, n, gap, w = ob.correspond(v + delta(field), f, c, 3800)
        good = (w > 0.3) & (abs(gap) < 0.016) & ((free[tri] * bc).sum(1) > 0.38)
        if good.sum() < 30:
            break
        row = np.arange(len(tri)).repeat(3)
        B = sparse.csr_matrix(
            (bc.ravel(), (row, tri.ravel())), shape=(len(tri), len(v))
        )
        A = sparse.hstack([sparse.diags(coord) @ B for coord in n.T], format="csr")
        weight = kappa * good * w / (1 + (gap / 0.005) ** 2)
        left = A.T @ sparse.diags(weight)
        rhs = left @ (A @ field.T.ravel() - gap)
        step = linear(mat + left @ A, rhs).reshape(2, -1).T
        field += 0.85 * (step - field)
        report.append(float(np.median(abs(gap[good])) * 1000))
    return delta(field), report


class Tracked:
    def __init__(self, sensor, v, q, delta, quality=1.0, outline=1.0):
        self.sensor, self.delta, self.quality, self.outline = (
            sensor,
            delta,
            quality,
            outline,
        )
        self.view, self.cam = sensor.view, sensor.cam
        self.frame = surface_frame(v, v + delta, q)
        self.fields = sensor.fields

    def scatter(self, v, n, f):
        rot = np.einsum("ni,nij->nj", n, self.frame)
        target, w, gap, zw, info = self.sensor.scatter(v + self.delta, rot, f)
        target = np.einsum("nj,nij->ni", target, self.frame)
        return target, w * self.quality, gap, zw * self.quality, info

    def contours(self, v, n, f):
        B, d, w = self.sensor.contours(v + self.delta, n, f)
        return B, d, w * self.outline * self.quality


def evaluate(sensor, v, q, free, delta=0):
    """Common projected surface and target pixels for shape and normal diagnostics."""
    ob, c = sensor.view, sensor.cam
    f = triangles(q)
    hit, b, z = ob.raster(v + delta, f, c)
    visible = hit >= 0
    use = visible & (interp(free[:, None], f, hit, b)[:, :, 0] > 0.40)
    area = cv2.dilate(use.astype("u1"), np.ones((31, 31), "u1")).astype(bool)
    # Ignore the open boundary at the support mask.
    area &= use | ~visible
    m = ob.mask
    overlap = (area & use & m).sum() / max(1, (area & (m | use)).sum())
    valid = use & sensor.fields["valid"]
    n = normals(v + delta, q)
    normal = unit(interp(n, f, hit[valid], b[valid])) @ rotate(c[None])[0].T
    target = sensor.fields["normal"][valid]
    degrees = np.degrees(np.arccos(np.clip(dot(normal, target), -1, 1)))
    return dict(
        pixels=int(len(degrees)),
        overlap=round(float(overlap), 5),
        deg=np.percentile(degrees, [50, 90]).round(3).tolist() if len(degrees) else [],
    )
