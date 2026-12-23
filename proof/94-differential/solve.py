"""Fit one depth offset per movable cage point from gradients after subdivision."""

import argparse, json, time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from PIL import Image, ImageDraw

from fields import (
    relief,
    ROOT,
    CACHE,
    subdivision,
    mobility,
    front,
    trellis,
    edge_targets,
    maps,
)
from compare import profile, references, render
from conform import neighbor
from base import triangles, unit


def system(v, f, op, safe):
    # Unknowns live on the authored cage. Integrate on its visible limit surface.
    use = np.flatnonzero(safe > 0.005)
    identity = sparse.eye(len(v), format="csr")[:, use]
    support = op @ identity
    lap = (sparse.eye(len(v)) - neighbor(len(v), f)) @ identity
    # Screen every component. Taper at the boundary, with exact Dirichlet conditions
    # for the oral and optical seam supports.
    penalty = sparse.diags(0.078**2 + (1.0 - safe[use]) ** 4 * 1.52) + 0.25**2 * (
        lap.T @ lap
    )
    return identity, support, penalty


def equations(p, support, edges):
    i, j, n, w = edges
    vector = p[j] - p[i]
    length = np.linalg.norm(vector, axis=1)
    # A deformed tangent e should lie in the plane orthogonal to the observation.
    factor = 1 / np.maximum(length, 0.6)
    target = -(n * vector).sum(axis=1) * factor
    a = sparse.diags(n[:, 2] * factor) @ (support[j] - support[i])
    return a, target, w


def robust(rows, regularizer):
    a = sparse.vstack([item[0] for _, item in rows]).tocsr()
    y = np.concatenate([item[1] for _, item in rows])
    conf = np.concatenate([factor * item[2] for factor, item in rows])
    weight = conf
    for _ in range(4):
        b = a.T @ sparse.diags(weight)
        z = spsolve((b @ a + regularizer).tocsc(), b @ y)
        residual = abs(a @ z - y)
        weight = conf * np.minimum(1, 0.24 / np.maximum(0.001, residual))
    return z


def project(p, tri, dz):
    # A folded or unusually stretched triangle is a more serious regression
    # than a missed wrinkle. Test local orientation and stretch on the actual
    # triangles, keeping the support of the hard locks exactly zero.
    a, b, c = p[tri].transpose(1, 0, 2)
    src = unit(np.cross(b - a, c - a))
    original = p[tri] - p[np.roll(tri, 1, 1)]
    lengths = np.linalg.norm(original, axis=2)
    idx = (lengths > 0.01).all(axis=1) & (np.linalg.norm(src, axis=1) > 0.9)
    q = p.copy()
    q[:, 2] += dz
    aa, bb, cc = q[tri].transpose(1, 0, 2)
    changed = unit(np.cross(bb - aa, cc - aa))
    dd = np.linalg.norm(q[tri] - q[np.roll(tri, 1, 1)], axis=2)
    ratio = dd[idx] / lengths[idx]
    dot = (src[idx] * changed[idx]).sum(1)
    return dict(
        inversions=int((dot <= 0).sum()),
        minDot=round(float(dot.min()), 4),
        extremeStretch=np.round([ratio.min(), ratio.max()], 4).tolist(),
        p99Change=round(float(np.percentile(abs(ratio - 1), 99)), 4),
    )


def fit(name, raw=False, front_only=False, radius=0.36, protect=True):
    from constraint import profile_penalty, gradients, constrained

    t0 = time.monotonic()
    v, f, _, scale = relief.surface(name)
    m, q = subdivision(f, len(v))
    p = m @ v
    top = q[p[q, 1].max(1) > -130]
    safe, hard = mobility(v, f, m, protect)
    normal, z = maps(p, top)
    identity, support, R = system(v, f, m, safe)
    if not raw:
        R = R + profile_penalty(p, z, support)
        surfaces = [gradients(p, top, support), gradients(v, f, identity)]
    projection = {}
    proposals = {}
    for label, field in [("front", front), ("solid", trellis)]:
        if front_only and label != "front":
            continue
        data = edge_targets(p, normal, z, top, *field(name))
        proposals[label] = equations(p, support, data)
    result = {"control": np.zeros(len(v))}
    for key, coeff in [
        ("solid", [0.0, 1.0]),
        ("front", [1.0, 0.0]),
        ("both", [0.64, 0.36]),
    ]:
        if front_only and key != "front":
            continue
        rows = [(w, d) for w, d in zip(coeff, proposals.values()) if w]
        coeffs = robust(rows, R)
        value = 3.7 * np.tanh(coeffs / 3.7)
        if not raw:
            value, projection[key] = constrained(value, surfaces, radius)
        result[key] = identity @ value
    dest = CACHE / name
    if not protect:
        dest = dest / "unlocked"
    prefix = "raw-" if raw else ("" if radius == 0.36 else f"r{radius:.2f}-")
    dest.mkdir(parents=True, exist_ok=True)
    stats = dict(
        secondsFit=round(time.monotonic() - t0, 3),
        scale=scale,
        variables=int(identity.shape[1]),
        lockCount=len(hard),
        projection=projection,
        observations={k: len(e[1]) for k, e in proposals.items()},
    )
    if front_only:
        # This is the build path. Don't open generated solids, profiles or
        # oblique comparison files, even if a benchmark is already cached.
        delta = result["front"].astype("f")
        if abs((m @ delta)[hard]).max() > 1e-10 or not np.isfinite(delta).all():
            raise ValueError("Invalid sculpt or motion of a protected margin")
        np.savez(dest / "front-only.npz", front=delta, scale=scale, locked=hard)
        (dest / "front-only.json").write_text(json.dumps(stats, indent=2))
        print(name, stats, flush=True)
        return
    np.savez(
        dest / (prefix + "cage.npz"),
        **{k: x.astype("f") for k, x in result.items()},
        v=v,
        f=f,
        scale=scale,
        locked=hard,
    )
    # Only now open the two independent obliques. Score identical pixels for
    # all branches, including the control. The near profile was used in 85.
    score_mask = np.load(relief.CACHE / name / "trial.npz")["weight"] > 0.68
    checks = {}
    for view in ("left45", "right45"):
        target, valid = relief.witness(name, view, normal)
        sel = valid & score_mask
        checks[view] = (target[sel], sel)
    refs = references(name)
    img = Image.new("RGB", (300 * (1 + len(result)), 790), "#232b33")
    draw = ImageDraw.Draw(img)
    ref = Image.open(ROOT / ".cache/take84" / name / "front.png").convert("RGB")
    ref.thumbnail((300, 370))
    img.paste(ref, ((300 - ref.width) // 2, 45))
    ref = refs[1][1]
    ref.thumbnail((300, 370))
    img.paste(ref, ((300 - ref.width) // 2, 415))
    draw.text(
        (10, 12), name.title() + "  /  source and check", fill="#efcc97", font_size=16
    )
    for k, (label, delta) in enumerate(result.items()):
        dz = m @ delta
        if not np.isfinite(dz).all() or abs(dz[hard]).max() > 1e-10:
            raise ValueError(f"{label} changed a protected margin")
        position = p.copy()
        position[:, 2] += dz
        obs = normal if k == 0 else maps(position, top)[0]
        record = project(p, triangles(top), dz)
        for side, (target, sel) in checks.items():
            ang = np.rad2deg(np.arccos(np.clip((target * obs[sel]).sum(1), -1, 1)))
            record[side] = np.round([ang.mean(), np.percentile(ang, 95)], 3).tolist()
        line = profile(position, top)
        record["profile"] = np.round(
            [abs(line - ref).mean() for ref, _ in refs], 3
        ).tolist()
        record["maxMm"] = round(float(abs(dz).max()), 3)
        stats[label] = record
        x = 300 * (1 + k)
        draw.text(
            (x + 10, 5),
            f"{label}     right {record['profile'][1]:.2f} mm",
            fill="#efcc97",
            font_size=16,
        )
        draw.text(
            (x + 10, 24),
            f"oblique {record['left45'][0]:.1f} / {record['right45'][0]:.1f} deg",
            fill="#fff2db",
            font_size=14,
        )
        for j, angles in enumerate([(31, -11, -0.93), (-57, 8, 0.98)]):
            img.paste(render(position, top, *angles), (x, 45 + 370 * j))
    stats["secondsTotal"] = round(time.monotonic() - t0, 3)
    img.save(dest / (prefix + "form.jpg"), quality=96)
    (dest / (prefix + "score.json")).write_text(json.dumps(stats, indent=2))
    print(name, stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--raw", action="store_true")
    p.add_argument("--front-only", action="store_true")
    p.add_argument(
        "--unlocked", action="store_true", help="Replay the failed scalp control"
    )
    p.add_argument("--radius", type=float, default=0.36)
    args = p.parse_args()
    if args.front_only and (args.raw or args.radius != 0.36):
        p.error("Builds require the frozen projection settings")
    if args.radius <= 0 or args.radius >= 1:
        p.error("Use a gradient limit strictly between 0 and 1")
    for n in args.names:
        fit(n, args.raw, args.front_only, args.radius, not args.unlocked)
