"""Transfer complete cuts onto a rig with independently moving head, neck and collar."""

from rig import ROOT, CACHE, SPEECH, DEV, source, anchors, binding_body, digest
from bind import Rig
import time, json
import numpy as np
from scipy.ndimage import maximum_filter, gaussian_filter1d
from scipy.spatial import cKDTree
from base import unit, ramp
from hair_segments import Surface
from hair_contact import Contacts
from hair_drape import settle, lengths
from raster import raster


def transfer(p, root):
    """Fit global scale and shear, then interpolate displaced scalp samples.

    Pin exactly. Fade a small root residual over distance, preserving flow
    at the temples. Rotation relative to world axes is free.
    """
    before = p[:, 0].mean(0)
    after = root.mean(0)
    x, y = p[:, 0] - before, root - after
    lam = 20**2 * len(p)
    mat = np.linalg.solve(x.T @ x + lam * np.eye(3), x.T @ y + lam * np.eye(3))
    residual = y - x @ mat
    a = (p - before) @ mat + after
    tree = cKDTree(x)
    flat = p.reshape(-1, 3)
    for start in range(0, len(flat), 32768):
        end = start + 32768
        ds, j = tree.query(flat[start:end] - before, k=14)
        w = 1 / (64 + ds**2) ** 2
        offset = np.einsum("ij,ijk->ik", w, residual[j]) / w.sum(1, keepdims=True)
        a.reshape(-1, 3)[start:end] += offset * ramp(64, 8, ds[:, 0, None])
    arc = np.cumsum(
        np.c_[np.zeros(len(p)), np.linalg.norm(np.diff(a, axis=1), axis=2)], 1
    )
    a += (root - a[:, 0])[:, None] * ramp(22, 0, arc[..., None])
    return a, mat


class Collar(Contacts):
    """Upper bound across all measured positions on the *moving* jacket."""

    scale = 2.0
    size = 960

    def __init__(self, data, center):
        self.center = center
        self.top = np.full((self.size, self.size), -10000.0, dtype="f")
        for v in data["coat"]:
            local = v - self.center
            _, _, z = raster(
                np.c_[self.pixel(local[:, [0, 2]]), local[:, 1]], data["g"], self.size
            )
            np.maximum(self.top, z, out=self.top)
        self.top = maximum_filter(self.top, 11)


def outward(p, center):
    d = p - center
    d[..., 1] *= ramp(-91, -38, d[..., 1])
    return unit(d)


def escape(surface, guide, normal):
    """Search a fan of short swept curves around a concave attachment.

    An ear can occlude the first tangent. Simply growing the normal
    correction then stretches the first segment straight through it.
    Keep the pin and try smooth departures that join the original flow.
    """
    up = unit(np.array([0.0, 1.0, 0.0]) - normal[1] * normal)
    if np.linalg.norm(up) < 0.1:
        up = np.array([1.0, 0.0, 0.0])
    right = np.cross(normal, up)
    t = np.linspace(0, 1, len(guide))
    for radius in (4.0, 8.0, 14.0):
        axes = unit(
            np.array(
                [
                    normal + y * up + x * right
                    for x in np.linspace(-1, 1, 9)
                    for y in np.linspace(-1, 1, 9)
                ]
            )
        )
        # A local bend instead of a discontinuous first chord. Limit the
        # pull of a guide already kinked by the initial transfer.
        original = gaussian_filter1d(guide, len(guide) / 10, axis=0, mode="nearest")
        original -= original[0] - guide[0]
        bump = (1 - (1 - t) ** 4)[None, :, None]
        path = guide[0] + radius * axes[:, None] * bump
        path += (original - guide[0]) * ramp(0.04, 0.64, t)[None, :, None]
        valid = ~np.any(surface.trace(path) >= 0, axis=1)
        if not valid.any():
            continue
        feasible = path[valid]
        score = np.mean(np.linalg.norm(feasible - guide, axis=2), axis=1)
        # Prefer outward, upward exits with room to either side.
        for offset in (up, -up, right, -right):
            probe = feasible + offset * 1.35 * bump
            score += np.any(surface.trace(probe) >= 0, axis=1) * 10
        return feasible[score.argmin()]
    raise ValueError("No unobstructed departure")


def clear(surface, q, center, nor, pad=1.6):
    """Raise penetrations using outside-in ray depths, then repair tangent chords.

    All displacements act on a copy. Skip only the root contact itself.
    """
    p = q.copy()
    arc = np.cumsum(
        np.c_[np.zeros(len(p)), np.linalg.norm(np.diff(q, axis=1), axis=2)], 1
    )
    active = np.arange(len(p))
    for k in range(8):
        if not len(active):
            break
        a = p[active].copy()
        d = outward(a, center)
        edge = ramp(0, 14, arc[active, :, None])
        d = unit((1 - edge) * nor[active, None] + edge * d)
        margin = pad * ramp(0, 7, arc[active])
        reach = 68.0
        hit, r = surface.test(a + d * reach, a - d * margin[..., None])
        amount = np.where(hit >= 0, (reach + margin) * (1 - r), 0.0)
        amount[:, 0] = 0
        # The first contact leaves the tangent plane outward, even on a
        # short guide. Keep the corresponding transfer vertex locked.
        chord = a[:, 1] - a[:, 0]
        exit = np.minimum(np.maximum(0.075, 0.17 * np.linalg.norm(chord, axis=1)), 0.73)
        amount[:, 1] = np.maximum(amount[:, 1], exit - (chord * nor[active]).sum(1))
        if k:
            crossed = surface.trace(a) >= 0
            move = np.pad(crossed, ((0, 0), (1, 0)))
            move[:, 1:-1] |= crossed[:, 1:]
            amount = np.maximum(amount, move * (0.42 + 0.4 * k))
        adjustment = d * amount[..., None]
        blend = gaussian_filter1d(adjustment, 1.3, axis=1, mode="nearest")
        a += np.where((amount > 0)[..., None], adjustment, blend)
        a[:, 0] = q[active, 0]
        p[active] = a
        bad = (surface.trace(a) >= 0).any(1)
        active = active[bad]
    for i in active:
        p[i] = escape(surface, q[i], nor[i])
    return p, len(active)


def hits(surface, p):
    return int((surface.trace(p) >= 0).any(1).sum())


def plan(data, rig, style):
    g, tri, info = source(style)
    skin = rig.skin()
    root, nor, faces, weights, metrics = anchors(data, tri, g["bary"], skin)
    center = data["eye"] + [0, 17, -73]
    obstacle = Surface(skin, data["f"])
    p = g["points"]
    straight = p + (root - p[:, 0])[:, None]
    warped, mat = transfer(p, root)
    collar = Collar(data, center)
    clean, remainder = clear(obstacle, warped, center, nor)
    draped, drape = settle(collar, clean)
    final, remaining = clear(obstacle, draped, center, nor)

    def score(a):
        return dict(
            head=hits(obstacle, a),
            collar=int((a[:, 2:, 1] < collar.height(a[:, 2:])).any(1).sum()),
            medianArc=float(np.median(lengths(a))),
            maxArc=float(np.max(lengths(a))),
            drift=float(np.max(np.linalg.norm(a[:, 0] - root, axis=1))),
        )

    metrics.update(
        raw=score(straight),
        warp=score(warped),
        contact=score(final),
        settle=drape,
        matrix=mat.tolist(),
        departures=[remainder, remaining],
    )
    return dict(
        points=final,
        faces=faces,
        bary=weights,
        normal=nor,
        center=center,
        fine=g["fine"],
        phase=g["phase"],
        soft=g["soft"],
        release=g["release"],
        uid=np.arange(len(p)),
        style=style,
    ), metrics


def fit(n, style, folder):
    start = time.monotonic()
    folder.mkdir(exist_ok=True, parents=True)
    data = binding_body(n)
    path = SPEECH / n / "roundtrip.glb"
    fit, metrics = plan(data, Rig(path), style)
    meta = dict(
        person=n,
        donor=style,
        motion=digest(path),
        master=digest(ROOT / "exports" / style / "hair/master.npz"),
    )
    np.savez(folder / "guides.npz", **fit)
    metrics.update(**meta, seconds=round(time.monotonic() - start, 2))
    (folder / "fit.json").write_text(json.dumps(metrics, indent=2))
    print(n, style, metrics, flush=True)


def arguments():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("people", nargs="+", choices=DEV + ["sanaa", "lev"])
    parser.add_argument("--style", choices=DEV)
    parser.add_argument("--variant", default="")
    args = parser.parse_args()
    if args.variant and (
        not args.variant.isidentifier() or args.variant in ("v1", "v2", "v3")
    ):
        parser.error("Choose a new variant directory name")
    for n in args.people:
        style = args.style or (n if n in DEV else "mara")
        yield n, style, CACHE / n / args.variant


if __name__ == "__main__":
    for args in arguments():
        fit(*args)
