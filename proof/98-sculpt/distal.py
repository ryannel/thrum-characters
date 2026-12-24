"""Native-image nail observations referenced to the existing control-cage UVs."""

from target import SUBJECT, read, write, digest, HOME
from harness.nails import nail_faces, support, responses, chain
from harness.patch import mask
from harness.elastic import limit_operator
from tiles import make_frame
from bind import load
from multires import limit
from studio import save, board
from PIL import Image
import cv2
import argparse
import time
import numpy as np


def marker(face, q):
    # The centre of a footprint in continuous level-zero coordinates.
    ids, w = support(q, face)
    return ids, w


def translation(fit, x, v, q):
    """Align the toe envelope, shared by every nail in the row, before searching."""
    from soles import lenses
    from harness.patch import subset
    from base import triangles
    from raster import raster

    ids, sub = subset(q, v[:, 1] < 0.2, 1)
    f = triangles(sub)
    shifts = {}
    for s in lenses(fit, x, ("front", "left45", "right45")):
        ob = s.view
        proj = ob.raw(v, s.cam)
        hit = raster(proj[ids], f, *ob.size)[0] >= 0
        for side, group in nail_faces("toenails").items():
            if (ob.name, side) in [("left45", "Right"), ("right45", "Left")]:
                continue
            centres = np.array(
                [p @ proj[i, :2] for i, p in (support(q, face) for face in group)]
            )
            pad = round(0.024 / ob.pitch)
            x0, y0 = np.maximum(0, np.rint(centres.min(0)).astype(int) - pad)
            u, vv = np.minimum(ob.size, np.rint(centres.max(0)).astype(int) + pad)
            target = hit[y0:vv, x0:u].astype("f")
            r = round(0.035 / ob.pitch)
            full = np.pad(ob.mask, r)[y0 : vv + 2 * r, x0 : u + 2 * r].astype("f")
            costs = cv2.matchTemplate(full, target, cv2.TM_SQDIFF)
            offset = np.array(np.unravel_index(costs.argmin(), costs.shape))[::-1] - r
            # Return millimetres. Each caller has its own sample pitch.
            shifts[ob.name + side] = (offset * ob.pitch * 1e3).tolist()
    return shifts


def run(source, seed, label, edge, sweep, plantar, align):
    t0 = time.monotonic()
    out = HOME / label
    out.mkdir(exist_ok=True, parents=True)
    spec = read(HOME / "lock.json")
    fit, x = load()
    src = HOME / source
    mesh = np.load(src / "level0.npz")
    v, q = mesh["v"], mesh["q"]
    path = HOME / seed / "base.npz"
    old = read(path.with_name("foot.json"))
    if digest(path) != old["sha256"] or digest(src / "level0.npz") != old["parent"]:
        raise ValueError("Check seed")
    delta = np.load(path)
    v[delta["idx"]] += delta["d"]
    v = limit(v, q)
    shifts = translation(fit, x, v, q) if align else {}
    steps = []
    pics = []
    for view in fit.views:
        if view.name not in ("front", "left45", "right45"):
            continue
        frame, _ = make_frame(view.name, spec)
        gain = np.array(frame.size) / view.size
        cam = x[fit.chunk[view.name]]
        pitch = 1.0e3 * view.pitch / gain.mean()
        pixels = (view.raw(v, cam)[:, :2] + 0.5) * gain - 0.5
        for key in ["Left", "Right"]:
            if (view.name, key) in [("left45", "Right"), ("right45", "Left")]:
                continue
            faces = nail_faces("toenails")[key]
            seeds = [marker(face, q) for face in faces]
            predicted = np.array([w @ pixels[idx] for idx, w in seeds])
            alignment = np.array(shifts.get(view.name + key, [0.0, 0.0])) / pitch
            centres = predicted + alignment
            widths = np.array([np.ptp(pixels[idx, 0]) for idx, w in seeds])
            pad = round((73.0 if align else (55.0 if sweep else 34.0)) / pitch)
            corner = np.floor(predicted.min(0)).astype(int) - pad
            hi = np.ceil(predicted.max(0)).astype(int) + pad
            rgb = np.array(frame.crop((*corner, *hi)))
            keep = mask(rgb)
            sets = [
                responses(
                    rgb,
                    keep,
                    pitch,
                    p - corner,
                    max(13.0, u),
                    colour=not edge,
                    sweep=sweep,
                    plantar=plantar,
                )
                for p, u in zip(centres, widths)
            ]
            linked = chain(sets, centres - corner, pitch, sweep)
            trace = rgb.copy()
            init = rgb.copy()
            for i, peak in enumerate(linked):
                pts = peak.xy + corner
                if peak.width:
                    steps.append(
                        dict(
                            view=view.name,
                            side=key,
                            index=i,
                            observed=((pts + 0.5) / gain - 0.5).tolist(),
                            raw=pts.tolist(),
                            start=predicted[i].tolist(),
                            shift_mm=((pts - predicted[i]) * pitch).tolist(),
                            score=peak.score,
                            confidence=peak.certainty,
                            projected_mm=[peak.width * pitch, peak.height * pitch],
                        )
                    )
                    col = (38, 230, 221) if peak.certainty > 0.225 else (248, 190, 66)
                    cv2.polylines(
                        trace,
                        [np.rint(peak.outline()).astype("i")],
                        True,
                        col,
                        1,
                        cv2.LINE_AA,
                    )
                ids = seeds[i][0]
                hull = cv2.convexHull(np.rint(pixels[ids] - corner).astype("i"))
                cv2.polylines(init, [hull], True, (12, 212, 246), 1, cv2.LINE_AA)
            print(view.name, key, [round(p.certainty, 2) for p in linked], flush=True)
            row = []
            for sample in [rgb, init, trace]:
                strip = Image.fromarray(
                    sample[
                        max(0, pad - 100) : min(
                            sample.shape[0], sample.shape[0] - pad + 105
                        ),
                        max(0, pad - 145) : min(
                            sample.shape[1], sample.shape[1] - pad + 159
                        ),
                    ]
                )
                strip.thumbnail((588, 278), Image.Resampling.LANCZOS)
                tile = Image.new("RGB", (594, 288), (36, 44, 55))
                tile.paste(strip, ((594 - strip.width) // 2, (288 - strip.height) // 2))
                row.append(tile)
            pics.append(row)
        del frame
    save(
        board(
            pics,
            ["Native", "Projected template", "Detected edges"],
            title=f"{SUBJECT.title}           •       Distal landmarks     /     both sides",
        ),
        out / "registration.jpg",
    )
    write(
        out / "distal.json",
        dict(
            source=spec["fingerprint"],
            parent=old["parent"],
            seed=old["sha256"],
            marks=steps,
            align_mm=shifts,
            seconds=time.monotonic() - t0,
        ),
    )
    print("seconds", time.monotonic() - t0, flush=True)


def controls(path, src, base, fit, c):
    meta = read(path / "distal.json")
    if meta["source"] != read(HOME / "lock.json")["fingerprint"] or meta[
        "parent"
    ] != digest(src / "level0.npz"):
        raise ValueError("Incorrect nail anchors")
    data = np.load(src / "level0.npz")
    v, q = data["v"], data["q"]
    ids, fields, _ = base
    S = limit_operator(q, len(v))
    p = S @ v
    local = (S[:, ids] @ fields.reshape(len(ids), -1)).reshape(len(v), 3, -1)
    info = []
    for rec in meta["marks"]:
        key = rec["view"]
        view = next(ob for ob in fit.views if ob.name == key)
        ids, w = marker(nail_faces("toenails")[rec["side"]][rec["index"]], q)
        motion = np.einsum("i,ijp->jp", w, local[ids])
        info.append(
            (
                view,
                c[fit.chunk[key]],
                w @ p[ids],
                motion,
                view.metric(np.asarray(rec["observed"])),
                rec,
            )
        )
    return info


def pairs(records, x, relative=False):
    from harness.plant import derivative
    from base import ramp

    J = []
    rhs = []
    weights = []
    groups = {}
    for view, c, point, motion, target, mark in records:
        now = point + motion @ x
        residual = target - view.metric(view.raw(now[None], c)[0, :2])
        M = derivative(np.tile(now, (2, 1)), c, view.height, np.eye(2))
        w = ramp(0.15, 0.32, mark["confidence"]) * (
            0.87 if view.name == "front" else 0.62
        )
        # Oblique projections are useful for depth, but not identical to the frontal design.
        if relative and view.name != "front":
            groups.setdefault((view.name, mark["side"]), []).append(len(rhs) // 2)
        else:
            w /= 1 + (np.linalg.norm(residual) / 0.007) ** 2
        J.extend(M @ motion)
        rhs.extend(residual)
        weights.extend((w, w))
    J, rhs, weights = np.asarray(J), np.asarray(rhs), np.asarray(weights)
    for indices in groups.values():
        idx = np.array(indices) * 2
        support = weights[idx]
        if support.sum() < 0.1:
            weights[idx] = weights[idx + 1] = 0.0
            continue
        for axis in (idx, idx + 1):
            J[axis] -= np.average(J[axis], weights=support, axis=0)
            rhs[axis] -= np.average(rhs[axis], weights=support)
        down = 1.0 + (rhs[idx] ** 2 + rhs[idx + 1] ** 2) / (0.005**2)
        weights[idx] /= down
        weights[idx + 1] /= down
    return J, rhs, weights


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", default="levelled")
    cli.add_argument("--edge", action="store_true")
    cli.add_argument("--sweep", action="store_true")
    cli.add_argument("--plantar", action="store_true")
    cli.add_argument("--align", action="store_true")
    cli.add_argument("--seed", default="soles2")
    cli.add_argument("--label", required=True)
    run(**vars(cli.parse_args()))
