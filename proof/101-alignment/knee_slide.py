"""Install an angle-driven knee corrective on a dual-quaternion master."""

from time import monotonic
import argparse
import numpy as np
from target import HOME
from inspect_master import open_file, bpy
from master import AXES
from surface_bind import read_base, read_skeleton, read_weights
from body_guides import transforms
from perform import setup
from rig_shapes import rotation, mesh
from harness.correctives import descendant_weights
from harness.knee import knee, slide, support
from installed import prepare
from canthus100 import shape
from slide100 import source, channel
from carrier import save


def attach(body, side, delta):
    keys = body.data.shape_keys
    base = shape(keys.key_blocks[0].data)
    name = "Corrective Knee slide " + side
    parent = "Corrective " + side + "Leg Bend"
    if name in keys.key_blocks or not keys.key_blocks[parent].mute:
        raise ValueError("Need a fresh carrier with retired leg correctives")
    dr = channel(body, name, base + delta @ AXES.T * 0.001)
    source(dr, "a", keys, parent)
    dr.expression = "a*a"
    keys.key_blocks[name].slider_max = 1.5
    body.data.update()
    return keys.key_blocks[name]


def solve(src, floor):
    keys, rig, _, _, _ = setup(src, 0)
    body = bpy.data.objects["Master"]
    if not body.modifiers["Deformation"].use_deform_preserve_volume:
        raise ValueError("Expected the dual quaternion carrier")
    names, _, parents = read_skeleton(rig)
    parent = {n: names[p] if p >= 0 else None for n, p in zip(names, parents)}
    weights = read_weights(body, body.data, names)
    joints = transforms(rig)
    v, q = read_base(body)
    v = v @ AXES * 1000.0
    changes = {}
    info = {}
    for side in ("Left", "Right"):
        joint = side + "Leg"
        mix = descendant_weights(names, parent, weights, joint)
        swing = knee(v, joints, side, mix)
        free = support(v, joints, side)
        delta, target, stats = slide(v, q, swing, free, floor=floor)
        # Compare with *actual* Blender before and after the edit. The
        # isolated model cannot see other corrective or modifier residuals.
        rotation(rig, joint, swing.vector)

        def error(expected):
            d = mesh(body) @ AXES * 1000.0 - expected
            return float(np.max(np.linalg.norm(d[free > 0], axis=1)))

        before = error(swing.posed)
        key = attach(body, side, delta)
        after = error(target)
        if (
            max(before, after) > 0.12
            or abs(key.value - 1.0) > 0.0001
            or not np.isfinite(delta).all()
        ):
            raise ValueError(
                f"{side}: isolated knee disagrees with authoring rig {before}, {after}"
            )
        rotation(rig, joint, np.zeros(3))
        info[side] = dict(
            vector=swing.vector.tolist(),
            initial_error_mm=before,
            error_mm=after,
            solver=stats,
        )
        changes[side] = delta
        print(
            side,
            round(before, 4),
            round(after, 4),
            round(stats["max_mm"], 3),
            flush=True,
        )
    return changes, info


def run(master, label, floor=0.68):
    start = monotonic()
    cfg, src, out = prepare(master, label, "joint_slide")
    changes, info = solve(src, floor)
    # Do not save the test pose or the temporary action overrides.
    body, rig = open_file(src)
    for side, delta in changes.items():
        attach(body, side, delta)
    save(label, cfg, src, out, "joint_slide", start, floor=floor, results=info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--floor", type=float, default=0.68)
    run(**vars(cli.parse_args()))
