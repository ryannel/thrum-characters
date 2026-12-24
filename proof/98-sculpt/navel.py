"""Anatomical registration of the central abdominal fold, in the same quad surface."""

import argparse
import time
import numpy as np
import cv2
from target import SUBJECT, read, HOME, write, digest
from tiles import make_frame
from studio import save, board, image
from bind import load
from relief import instrument
from harness.space import delta, BODY
from harness.orbit import rotate
from harness.patch import subset
from harness.elastic import all_halves, limit_operator
from harness.surface import ratio
from harness.contact import crossings
from multires import limit
from base import ramp, normals, triangles
from anatomy_review import draw, camera
from sculpt_layers import inherit

VIEWS = ("front", "left45", "right45")


def seed():
    # The strongest inward target locates the region, never dictates its shape.
    move = delta("stomach/stomach-navel-in")[:BODY]
    return int(np.argmax(abs(move[:, 2])))


def luminance(rgb):
    return np.log(
        np.maximum(14, np.asarray(rgb, dtype="f") @ np.array([0.50, 0.36, 0.14], "f"))
    )


def estimate(rgb, pitch):
    # Source pixels, Y down, pitch in millimetres.
    y = luminance(rgb)
    pitch = float(pitch)
    a = cv2.GaussianBlur(y, (0, 0), 0.48 / pitch)
    b = cv2.GaussianBlur(y, (0, 0), 4.8 / pitch)
    yy, xx = np.indices(y.shape)
    d = np.hypot(xx - y.shape[1] / 2, yy - y.shape[0] / 2) * pitch
    score = (b - a) * ramp(25.0, 11.0, d)
    row, col = np.unravel_index(score.argmax(), score.shape)
    peak = score[row, col]
    if peak < 0.115:
        raise ValueError("No dark crease at the predicted anatomical site")
    ix = (np.arange(y.shape[1]) - col) * pitch
    strip = score * np.exp(-0.5 * (((yy - row) * pitch) / 4.2) ** 2)
    height = np.argmax(strip, axis=0)
    top = np.max(strip, axis=0)
    active = (top > max(0.07, 0.103 * peak)) & (abs(ix) < 17)
    if active.sum() * pitch < 3:
        raise ValueError("Insufficient crease support")
    bounds = np.flatnonzero(active)
    x0 = float(0.28 * (bounds[0] + bounds[-1]) + 0.44 * col)
    width = float((bounds[-1] - bounds[0]) * 0.5 * pitch)
    if not 3.0 <= width <= 16:
        raise ValueError("Uncertain crease width")
    u = (np.arange(len(top)) - x0) * pitch / width
    coef = np.polyfit(
        u[active], (height[active] - row) * pitch, 2, w=np.sqrt(top[active])
    )
    curvature = np.clip(coef[0], 0.04 * width, 0.54 * width)
    tilt = np.clip(coef[1], -0.28 * width, 0.28 * width)
    return dict(
        centre=[x0, float(row + coef[2] / pitch)],
        radius=width,
        curve=float(curvature),
        tilt=float(tilt),
        contrast=float(peak),
    )


def crops(v, index, radius_mm=37):
    fit, x = load()
    all_views = {}
    bank = read(HOME / "lock.json")
    for s in instrument(fit, x):
        key = s.view.name
        if key not in VIEWS:
            continue
        original, _ = make_frame(key, bank)
        factor = np.array(original.size) / s.view.size
        pos = (s.view.raw(v[[index]], s.cam)[0, :2] + 0.5) * factor - 0.5
        pitch = s.view.pitch * 1000 / float(factor.mean())
        pad = round(radius_mm / pitch)
        lo = np.rint(pos - pad).astype(int)
        box = (*lo, *(lo + 2 * pad))
        rgb = original.crop(box)
        lens = camera(s.view, box, original.size, rgb.size[::-1])
        all_views[key] = (lens, s.cam, rgb)
    return all_views


def registered_site(v, index, views):
    """Select an anatomical site with support in at least two fitted cameras."""
    from raster import sample

    delta = v - v[index]
    # The body template provides a coarse location. Allow a larger vertical
    # discrepancy within the continuous abdominal surface.
    distance = np.sum((delta / [0.026, 0.058, 0.042]) ** 2, axis=1)
    ids = np.flatnonzero(distance < 1)
    scores = []
    for key in VIEWS:
        cam, pose, rgb = views[key]
        y = luminance(rgb)
        pitch = cam.pitch * 1000
        high = cv2.GaussianBlur(y, (0, 0), 0.65 / pitch)
        low = cv2.GaussianBlur(y, (0, 0), 5.2 / pitch)
        # A crease darkens and then brightens across its short axis.
        # A one-sided intensity step has a very different signature.
        r = int(round(7 / pitch))
        trough = np.minimum(np.roll(high, r, 1), np.roll(high, -r, 1)) - high
        feature = cv2.GaussianBlur(
            np.clip(np.minimum(low - high, trough), 0, 0.66), (0, 0), 2.8 / pitch
        )
        scores.append(sample(feature, cam.raw(v[ids], pose)[:, :2]))
    values = np.sort(np.array(scores), axis=0)
    # Reject isolated dark edges, prefer points with a third observation.
    evidence = values[-2] + 0.6 * values[0] + 0.15 * values[-1]
    pick = int(np.argmax(evidence / (1 + distance[ids] * 0.60)))
    if values[-2, pick] < 0.034:
        raise ValueError("Insufficient independent support for the central fold")
    found = int(ids[pick])
    return found, dict(
        offset_mm=(delta[found] * 1000).round(3).tolist(),
        scores=np.array(scores)[:, pick].round(5).tolist(),
    )


def basis(x, y):
    return np.column_stack([np.ones(len(x)), x, y, x * x, y * y, x * y])


def shape(v, lens, cam, arc, depth=1.0, rim=1.0, pinch=0.28, mix=1.0):
    """Fit the unindented abdominal wall outside the pocket, then turn the lip inward."""
    R = rotate(cam[None])[0]
    p = lens.raw(v, cam)
    d = (p[:, :2] - arc["centre"]) * lens.pitch * 1000
    z = p[:, 2] * 1000
    # The rigid depth gauge is independent of the crop's position.
    scale = arc["radius"] / 8.8
    u, w = d.T / scale
    r = np.hypot(u, w)
    B = basis(u, w)
    ring = (r > 18) & (r < 35)
    ref = np.linalg.lstsq(B[ring], z[ring], rcond=None)[0]
    for _ in range(3):
        mass = 1 / (1 + ((B[ring] @ ref - z[ring]) / 1.5) ** 2)
        ref = np.linalg.lstsq(B[ring] * mass[:, None], z[ring] * mass, rcond=None)[0]
    support = ramp(28.0, 11.0, r)
    height = (arc["curve"] * (u / 8.8) ** 2 + arc["tilt"] * (u / 8.8)) / scale
    h = w - np.minimum(5.0, height)

    def g(x, y):
        return np.exp(-0.5 * (x * x + y * y))

    outer = 3.0 * g(u / 10.8, (w - 1.2) / 13.6)
    arch = (
        3.45 * g(u / 5.8, (w - 1.7) / 5.2)
        + 3.6 * g(u / 4.65, (h - 0.8) / 2.05)
        + 1.55 * g((u - 0.4) / 1.04, (w - 4.1) / 3.35)
    )
    lip = 1.24 * g(u / 6.8, (h + 2.9) / 1.85) + 0.53 * g(
        (abs(u) - 2.5) / 1.55, (w - 5.8) / 2.4
    )
    goal = B @ ref - scale * (outer + depth * arch - rim * lip)
    z1 = z + (goal - z) * support * mix
    dy = -pinch * h * g(u / 6.1, h / 3.5) * scale * support * mix
    screen = lens.metric(p[:, :2])
    screen[:, 1] -= dy * 0.001
    plane = (screen - cam[:2]) * (1.0 - z1[:, None] * 0.001 * cam[6]) / cam[2]
    posed = np.column_stack([plane, z1 * 0.001]) @ R + [0, lens.height / 2, 0]
    return np.where((support > 0)[:, None], posed, v)


def evidence(views, grids, q, out):
    rows = []
    report = {}
    for key in VIEWS:
        cam, c, rgb = views[key]
        images = [rgb]
        score = []
        aligned = []
        shifts = []
        pitch = cam.pitch * 1000.0

        def darkness(im):
            y = luminance(im)
            detail = np.maximum(
                0,
                cv2.GaussianBlur(y, (0, 0), 4.8 / pitch)
                - cv2.GaussianBlur(y, (0, 0), 0.68 / pitch),
            )
            yy, xx = np.indices(y.shape)
            return detail * ramp(
                18, 11, np.hypot(xx - 0.5 * y.shape[1], yy - 0.5 * y.shape[0]) * pitch
            )

        reference = darkness(rgb)
        for i, surface in enumerate(grids):
            buf = draw((surface, triangles(q), normals(surface, q)), cam, c)
            im = image(buf, light=-14, up=46)
            images.append(im)
            a = darkness(im)
            ref_centre = centre(rgb, pitch)
            try:
                shift = ref_centre - centre(im, pitch)
            except ValueError:
                if i:
                    raise
                # A flat baseline has no measurable shift. Score raw contrast
                # and leave alignment unobserved, never default to perfect.
                shifts.append(None)
                aligned.append(None)
            else:
                shifts.append(shift.round(4).tolist())
                offset = cv2.warpAffine(
                    a, np.c_[np.eye(2), shift / pitch], (a.shape[1], a.shape[0])
                )
                aligned.append(
                    float(
                        np.sum(reference * offset)
                        / (np.linalg.norm(reference) * np.linalg.norm(offset) + 1e-10)
                    )
                )
            score.append(
                float(
                    np.sum(reference * a)
                    / (np.linalg.norm(reference) * np.linalg.norm(a) + 1.0e-10)
                )
            )
        rows.append(images)
        report[key] = dict(raw=score, shape_only=aligned, offset_mm=shifts)
    save(
        board(
            rows,
            title=f"{SUBJECT.title}     /     Abdominal surface      •      fixed lens",
            labels=["Reference", "Prior", "Pocket and lip"],
        ),
        out / "arch.jpg",
        w=1270,
    )
    return report


def centre(im, pitch):
    y = luminance(im)
    d = np.maximum(
        0,
        cv2.GaussianBlur(y, (0, 0), 4.8 / pitch)
        - cv2.GaussianBlur(y, (0, 0), 0.68 / pitch),
    )
    yy, xx = np.indices(y.shape)
    a = np.stack([xx - 0.5 * y.shape[1], yy - 0.5 * y.shape[0]], 2) * pitch
    w = d**1.65 * ramp(18, 9, np.linalg.norm(a, axis=2))
    if w.sum() < 1:
        raise ValueError("No visible centre")
    return (a * w[:, :, None]).sum((0, 1)) / w.sum()


def recenter(views, arc, make, q, iterations):
    if not iterations:
        return arc, []
    lens, cam, _ = views["front"]
    R = rotate(cam[None])[0]
    offset = np.zeros(2)
    trace = []
    identity = np.array(arc["centre"])

    def current():
        return dict(arc, centre=(identity + offset / (lens.pitch * 1000)).tolist())

    for i in range(iterations):
        surface = make(current())
        matrices = []
        distances = []
        for k in VIEWS:
            ob, c, rgb = views[k]
            buf = draw((surface, triangles(q), normals(surface, q)), ob, c)
            im = image(buf, light=-14, up=46)
            gap = centre(rgb, ob.pitch * 1000) - centre(im, ob.pitch * 1000)
            ax = np.diag([1.0, -1.0]) @ rotate(c[None])[0][:2]
            M = ax @ R[:2].T @ np.diag([1.0, -1.0])
            w = 1.0 / np.sqrt(1.0 + np.dot(gap, gap) / 25.0)
            matrices.append(w * M)
            distances.append(w * gap)
        A = np.vstack(matrices)
        rhs = np.hstack(distances)
        trace.append(dict(offset=offset.tolist(), rms=float(np.mean(rhs**2) ** 0.5)))
        change = np.linalg.solve(A.T @ A + np.eye(2) * 0.24, A.T @ rhs - 0.25 * offset)
        offset = np.clip(offset + 0.84 * change, -4.0, 4.0)
    return current(), trace


def run(source, label, depth, rim, pinch, mix, iterations, register=False):
    opts = locals().copy()
    t0 = time.monotonic()
    src = HOME / source
    dest = HOME / label
    if src == dest:
        raise ValueError("New label required")
    dest.mkdir(exist_ok=True, parents=True)
    layer = dict(np.load(src / "level3.npz"))
    index = seed()
    world = limit(layer["v"], layer["q"])
    site = None
    if register:
        index, site = registered_site(world, index, crops(world, index, 74))
        print("site", site, flush=True)
    views = crops(world, index)
    lens, cam, rgb = views["front"]
    arc = estimate(rgb, lens.pitch * 1000)
    print(arc, flush=True)
    idx, q = subset(layer["q"], np.linalg.norm(world - world[index], axis=1) < 0.105, 3)
    v = world[idx]
    control = layer["v"][idx]
    start = v.copy()
    # Compensate for limit smoothing without moving any tangent boundary.
    M = limit_operator(q, len(idx))

    def controls(observed):
        motion = shape(v, lens, cam, observed, depth, rim, pinch, mix) - v
        raw = motion.copy()
        for _ in range(2):
            raw += 0.80 * (motion - M @ raw)
        return raw

    fitted, steps = recenter(
        views, arc, lambda signal: start + M @ controls(signal), q, iterations
    )
    raw = controls(fitted)
    after = start + M @ raw
    r = ratio(start, after, all_halves(q))
    rp = ratio(control, control + raw, all_halves(q))
    count = len(crossings(after, triangles(q))) + len(
        crossings(control + raw, triangles(q))
    )
    delta = np.zeros_like(world)
    delta[idx] = raw
    maximum = np.linalg.norm(raw, axis=1).max() * 1000
    scores = evidence(views, [start, after], q, dest)
    report = dict(
        options=opts,
        site=site,
        observed=arc,
        refined=fitted,
        trace=steps,
        source=digest(src / "level3.npz"),
        seconds=time.monotonic() - t0,
        min_area=float(min(r.min(), rp.min())),
        contacts=int(count),
        peak_mm=float(maximum),
        correlation=scores,
    )
    print(
        "minimum",
        report["min_area"],
        "contacts",
        count,
        "peak",
        maximum,
        "contrast",
        scores,
        flush=True,
    )
    if count or report["min_area"] < 0.35:
        write(dest / "reject.json", report)
        raise ValueError("Reject foldover")
    inherit(src, dest, 3, layer, delta)
    write(dest / "navel.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", default="photo7")
    cli.add_argument("--label", required=True)
    cli.add_argument("--register", action="store_true")
    cli.add_argument("--iterations", type=int, default=3)
    for k, v in dict(depth=1.0, rim=1.0, pinch=0.28, mix=1.0).items():
        cli.add_argument("--" + k, type=float, default=v)
    run(**vars(cli.parse_args()))
