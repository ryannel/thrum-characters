"""Evaluate a rigged socket prior transported as one unit and joined to the current face."""

from time import monotonic
from functools import partial
import argparse
import numpy as np
from plate105 import seed, apply, correct, valid, OUT, checksum, compare_pair
from fixtures import camera
from orbital import RINGS
from harness.socket import lining
from base import ramp

# R&D geometry only. This template has a clean open and closed pair.
SOURCE = OUT.parent / "sculpt98/E/contour4Skin"


def training(src):
    pins = {}
    bank = []
    for name in ("level0", "face", "blink"):
        file = src / (name + ".npz")
        pins[name] = checksum(file)
        with np.load(file) as h:
            bank.append(dict(h))
    return bank, pins


def pose_frame(c, r, centroid, target_r, rows, left, v, front, mode):
    # Work in mm. Fit the medial-lateral axis and preserve the stop on the
    # articulated globe. Use the original detector only for a neutral canthus.
    new = centroid.copy()
    new[2] -= 1.03
    sign = 1 if left else -1
    cam = camera(front)
    key, _, pupil = RINGS[int(left)]
    reference = front["series"]["smile"]
    p = np.asarray(reference["neutral"])
    a, b = p[[key[0], key[-1]]]
    desired = p[pupil]
    basis = v[rows[2, [0, 13]]] - c
    ref = (b - a) * sign
    target = np.linalg.norm(ref) * reference["pitch"]
    estimate = np.linalg.norm(basis[1] - basis[0])
    inherited = target_r[2] / 12.45
    scale = np.clip(0.55 * inherited + 0.45 * target / estimate, 0.91, 1.076)
    if mode == "prior":
        scale = inherited
    p0 = cam.project(basis * scale + new)
    span = (p0[1] - p0[0])[:2] * sign
    theta = np.arctan2(span[1], span[0]) - np.arctan2(ref[1], ref[0])
    theta = np.clip(theta, -0.135, 0.135) if mode != "prior" else 0.0
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    frame = rot.T * scale
    tip = new + np.array([0.0, 0.0, scale * r[2] - 1.5])
    start = cam.project(tip)
    end = cam.project(basis @ frame + new)
    offset = 0.5 * (desired - start[:2]) + 0.5 * ((a + b) / 2.0 - end[:, :2].mean(0))
    shift = cam.back(np.r_[start[:2] + offset, start[2]]) - tip
    if mode != "prior":
        new[:2] += np.clip(shift[:2], -1.6, 1.6)
    return (
        new,
        frame,
        r * scale,
        dict(
            scale=float(scale),
            theta=float(theta),
            width=float(target),
            predicted=float(estimate),
            aim_mm=shift.tolist(),
            center_mm=new.tolist(),
        ),
    )


def build(
    body, rig, root, cfg, *, mode, from_ring, coupled, arc, tether, equator, coarse
):
    start = monotonic()
    v, fields, q, charts, eyes = seed(body, rig, root, cfg)
    bank, pins = training(SOURCE)
    original, shape, optics = bank
    if not np.array_equal(q, original["q"]) or set(shape) != set(fields):
        raise ValueError("Check prior topology")
    src = original["v"]
    records = {}
    used = set()
    for side, (center, radius) in eyes.items():
        rows = charts[side]
        if not np.array_equal(rows, optics[side + "rings"]):
            raise ValueError("Wrong boundary")
        pocket = lining(q, rows[0])
        c, r = optics[side]
        new, M, R, stats = pose_frame(
            c * 1000.0,
            r * 1000.0,
            center * 1000.0,
            radius * 1000.0,
            rows,
            side == "Left",
            src * 1000.0,
            cfg["records"]["front"],
            mode,
        )
        if equator:
            stats["transverse_before"] = float(R[0])
            R[0] = R[1] * 24.2 / 23.7
            stats["transverse_after"] = float(R[0])
        # Keep the entire pocket. Taper only on rings away from the aperture.
        blend = ramp(11.5, from_ring, np.arange(len(rows)))
        w = np.zeros(len(v))
        w[rows] = blend[:, None]
        w[pocket] = 1.0
        ids = np.where(w > 0)[0]
        if used.intersection(ids):
            raise ValueError("Crossed the centreline")
        used.update(ids)
        target = (src[ids] - c) @ M + new * 0.001
        weight = w[ids, None]
        delta = weight * (target - v[ids])
        v[ids] += delta
        for key, d in fields.items():
            d[ids] += weight * (shape[key][ids] @ M - d[ids])
        center[:] = new * 0.001
        radius[:] = R * 0.001
        stats.update(
            peak=float(np.linalg.norm(delta, axis=1).max() * 1.0e3), count=len(ids)
        )
        records[side] = stats
    if tether:
        from harness.tarsus import tether as attach

        for side, (center, radius) in eyes.items():
            rows = charts[side]
            rear = lining(q, rows[0])
            for key, d in fields.items():
                if not key.startswith(("eyeBlink", "eyeLook")):
                    fields[key] = attach(v, d, rows, rear, center, radius, tether)
    if arc:
        from harness.lid_arc import Follow

        for side, (center, radius) in eyes.items():
            rows = charts[side]
            Follow().apply(fields, v, center, radius, rows, lining(q, rows[0]), side)
    apply(body, rig, v, fields, eyes)
    channels = correct(body, v, fields, q, charts, eyes) if coupled else []
    body.data.update()
    print("placed", cfg["actor"], records, flush=True)
    return dict(
        training=pins,
        fitting=records,
        mode=mode,
        from_ring=from_ring,
        coupled=coupled,
        channels=channels,
        arc=arc,
        tether=tether,
        equator=equator,
        coarse=coarse,
        seconds=round(monotonic() - start, 2),
    )


def run(
    tag,
    mode="corners",
    from_ring=5.0,
    coupled=True,
    arc=False,
    tether=0.0,
    equator=False,
    coarse=1.5,
    levels=(0, 2),
):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    fn = partial(
        build,
        mode=mode,
        from_ring=from_ring,
        coupled=coupled,
        arc=arc,
        tether=tether,
        equator=equator,
        coarse=coarse,
    )
    compare_pair(out, fn, levels, tag, start)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--mode", choices=["prior", "corners"], default="corners")
    cli.add_argument("--from-ring", type=float, default=5.0)
    cli.add_argument("--tether", type=float, default=0.0)
    cli.add_argument("--equator", action="store_true")
    cli.add_argument("--coarse", type=float, default=1.5)
    cli.add_argument("--arc", action="store_true")
    cli.add_argument("--uncoupled", dest="coupled", action="store_false")
    cli.add_argument("--levels", nargs="+", type=int, default=[0, 2])
    run(**vars(cli.parse_args()))
