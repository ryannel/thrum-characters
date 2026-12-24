"""Exercise hidden anatomy, independent facial states and lids after a fresh load."""

import time
import argparse
from target import SUBJECT, HOME, write, digest
from inspect_master import evaluated, open_file, render
from studio import save, board
from interior import components
import numpy as np
from raster import raster
import bpy


def actions():
    return {
        "rest": {},
        "soften": {"eyeBlinkLeft": 0.48, "eyeBlinkRight": 0.48},
        "closed": {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0},
        "smile": {
            "mouthSmileLeft": 0.5,
            "mouthSmileRight": 0.45,
            "cheekSquintLeft": 0.2,
            "cheekSquintRight": 0.2,
        },
        "look": {"eyeLookUpLeft": 0.8, "eyeLookUpRight": 0.8, "browInnerUp": 0.32},
        "lift": {
            "jawOpen": 0.26,
            "mouthSmileLeft": 0.34,
            "mouthSmileRight": 0.37,
            "mouthUpperUpLeft": 0.31,
            "mouthUpperUpRight": 0.3,
        },
        "speech": {
            "jawOpen": 0.46,
            "mouthFunnel": 0.35,
            "mouthLowerDownLeft": 0.15,
            "mouthLowerDownRight": 0.15,
        },
        "wide": {
            "jawOpen": 0.7,
            "mouthSmileLeft": 0.51,
            "mouthSmileRight": 0.49,
            "mouthUpperUpLeft": 0.37,
            "mouthUpperUpRight": 0.39,
        },
        "jaw": {"jawOpen": 1.0},
        "protrude": {"jawOpen": 0.68, "tongueOut": 1.0},
        "pucker": {"mouthPucker": 0.72, "mouthClose": 0.08, "jawOpen": 0.08},
        "lip closure": {"jawOpen": 0.28, "mouthClose": 0.28},
    }


def setup(folder, level):
    body, rig = open_file(folder)
    body.modifiers["Sculpt detail"].levels = level
    bpy.context.scene.frame_set(1)
    rig.animation_data.action = None
    keys = body.data.shape_keys
    keys.animation_data.action = None
    for b in rig.pose.bones:
        b.matrix_basis.identity()
    bpy.context.view_layer.update()
    v, t, r = evaluated(1)
    mask = (v[t, 1].mean(1) > 1450) & (v[t, 2].mean(1) > 12)
    return keys.key_blocks, rig, v, t[mask], r[mask]


def change(keys, weights):
    for k in keys[1:]:
        if not k.name.startswith("Corrective "):
            k.value = float(weights.get(k.name, 0))
    bpy.context.view_layer.update()
    return evaluated(1, False)


def openings(p, t, r, ref):
    # Fixed high magnification ortho probe around both eyes and one over the lips.
    # Aim derives from the iris centers, not pixel rows from any reference sheet.
    iris = np.unique(t[r == 2])
    c = ref[iris].mean(0)
    k = 9
    out = []
    for offset, w, h, regions in [
        ([0.0, 0.0, 0.0], 1152, 256, [1, 2, 3]),
        ([0.0, -66.0, 0.0], 800, 512, [4, 5, 6]),
    ]:
        pt = (p - c - offset) * [k, -k, 1.0] + [(w - 1) / 2, (h - 1) / 2, 0.0]
        hits, bar, z = raster(pt, t, w, h)
        mask = np.isin(r[hits], regions) & (hits >= 0)
        if regions[0] == 1:
            for a in np.split(mask, 2, axis=1):
                out.extend([float(a.sum() / k**2), float(a.sum(0).max() / k)])
        else:
            for region in regions:
                out.append(float((mask & (r[hits] == region)).sum() / k**2))
    return np.round(out, 4).tolist()


def sample(folder, level=1, full=False, states=None):
    start = time.monotonic()
    keys, rig, v, t, r = setup(folder, level)
    if states is None:
        states = actions()
    if full:
        states = states.copy()
        for k in keys[1:]:
            if k.name.startswith("Corrective "):
                continue
            blend = {k.name: 1.0}
            if k.name == "mouthClose":
                blend["jawOpen"] = 1.0
            if k.name == "tongueOut":
                blend["jawOpen"] = 0.68
            states[k.name] = blend
    report = {}
    thumbs = []
    eye = np.unique(t[np.isin(r, [1, 2, 3])])
    arch = np.unique(t[r == 4])
    for name, w in states.items():
        p = change(keys, w)
        counts, pairs = components(p, t, r)
        pixels = openings(p, t, r, v)
        jaw = rig.pose.bones.get("Jaw")
        angle = float(jaw.rotation_euler.x) if jaw else None
        entry = dict(
            contacts=counts,
            apertures=pixels,
            axis=angle,
            controls=w,
            teeth_mm=float(np.linalg.norm(p[arch] - v[arch], axis=1).max()),
            eyes_mm=float(np.linalg.norm(p[eye] - v[eye], axis=1).max()),
        )
        report[name] = entry
        if name in actions():
            print(
                name,
                counts,
                pixels,
                round(angle or 0, 3),
                round(entry["teeth_mm"], 1),
                flush=True,
            )
            aim = (0, 1565, 121)
            thumbs.append(
                render(
                    p,
                    t,
                    r,
                    size=(525, 565),
                    span=184,
                    focus=aim,
                    yaw=0,
                    pitch=0,
                    light=-29,
                    up=23,
                )
            )
        elif counts:
            print(name, counts, flush=True)
    tag = f"exercise{level}"
    if len(thumbs) == 12:
        save(
            board([thumbs[i : i + 4] for i in range(0, len(thumbs), 4)]),
            folder / (tag + ".jpg"),
            1830,
        )
    write(
        folder / (tag + ".json"),
        dict(
            source=digest(folder / SUBJECT.blend),
            level=level,
            states=report,
            seconds=round(time.monotonic() - start, 3),
        ),
    )
    print(
        "contact-free",
        sum(not a["contacts"] for a in report.values()),
        len(report),
        "elapsed",
        time.monotonic() - start,
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--level", type=int, default=1)
    cli.add_argument("--full", action="store_true")
    args = cli.parse_args()
    sample(HOME / args.label, args.level, args.full)
