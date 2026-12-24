"""Transfer joint-local corrective shapes from a cage-first master into morph-before-LBS."""

import time
import numpy as np
from scipy.spatial.transform import Rotation
from target import SUBJECT, HOME, read, write, digest
from inspect_master import open_file, bpy
from master import AXES
from surface_bind import read_skeleton, matrices
from harness.correctives import basis
from harness.reduction import skin
from multires import array


def poses(fraction=1.0):
    for joint, stops in basis():
        for name, value in stops:
            yield (
                "Corrective " + joint + " " + name,
                {joint: np.asarray(value) * fraction},
            )


def drivers(body):
    # Only the joint arcs are excited by poses(). An expression or blink
    # corrective on the same body would otherwise add a zero column here.
    joints = {name for name, _ in poses()}
    return [k for k in body.data.shape_keys.key_blocks if k.name in joints]


def rotation(rig, joint, angles):
    from mathutils import Matrix

    b = rig.data.bones[joint]
    R = Rotation.from_rotvec(np.deg2rad(angles)).as_matrix()
    B = np.array(b.matrix_local.to_3x3())
    p = rig.pose.bones[joint]
    p.rotation_mode = "QUATERNION"
    p.rotation_quaternion = Matrix(B.T @ AXES @ R @ AXES.T @ B).to_quaternion()


def mesh(body):
    graph = bpy.context.evaluated_depsgraph_get()
    graph.update()
    return array(body.evaluated_get(graph).data)


def collect(body, rig, stops, rest=None):
    """Sample independently of the timeline. Restore the original bind and action."""
    names = read_skeleton(rig)[0]
    keys = drivers(body)
    arm = body.modifiers["Deformation"]
    if (
        body.modifiers[0] != arm
        or not arm.show_viewport
        or arm.use_deform_preserve_volume
    ):
        raise ValueError("This transfer expects LBS on the base cage")
    bpy.context.scene.frame_set(1)
    pose0 = mesh(body)
    arm.show_viewport = False
    original = mesh(body)
    arm.show_viewport = True
    if rest is not None and np.max(np.abs(original - rest)) > 1.0e-6:
        raise ValueError("Not in bind")
    current = rig.animation_data.action
    slot = rig.animation_data.action_slot
    backup = {b.name: (b.rotation_mode, b.matrix_basis.copy()) for b in rig.pose.bones}
    rig.animation_data.action = None
    G = []
    a = []
    delta = []
    ideal = []
    frames = []
    try:
        for name, angles in stops:
            for joint, v in angles.items():
                rotation(rig, joint, v)
            target = mesh(body)
            G.append(matrices(body, rig, names))
            a.append([k.value for k in keys])
            arm.show_viewport = False
            unposed = mesh(body)
            arm.show_viewport = True
            delta.append(unposed - original)
            ideal.append(target)
            frames.append(name)
            for joint in angles:
                p = rig.pose.bones[joint]
                p.rotation_mode, p.matrix_basis = backup[joint]
    finally:
        arm.show_viewport = True
        for b in rig.pose.bones:
            if b.name in backup:
                b.rotation_mode, b.matrix_basis = backup[b.name]
        rig.animation_data.action = current
        rig.animation_data.action_slot = slot
        bpy.context.scene.frame_set(1)
    if np.max(abs(mesh(body) - pose0)) > 4.0e-6:
        raise ValueError("Bind did not restore")
    return dict(
        base=original,
        G=np.array(G),
        weights=np.array(a),
        names=[k.name for k in keys],
        delta=np.array(delta),
        ideal=np.array(ideal),
        frames=frames,
    )


def adjustments(bank, w):
    """Find corrections after taking each posed residual back through its blended map."""
    from harness.reduction import inverse_error

    inverse = []
    for A, d, target in zip(bank["G"], bank["delta"], bank["ideal"]):
        predicted = skin(bank["base"] + d, w, A)
        inverse.append(inverse_error(target - predicted, w, A))
    coeff = bank["weights"]
    if np.linalg.matrix_rank(coeff) < coeff.shape[1]:
        raise ValueError("Underspecified corrective shapes")
    return np.einsum(
        "ab,bij->aij", np.linalg.pinv(coeff), np.array(inverse), optimize=True
    )


def evaluate(folder, path, fractions, record):
    from scipy import sparse
    from harness.reduction import reduced
    from bind_study import check

    cache = read(path / "receipt.json")
    if (
        digest(folder / SUBJECT.blend) != cache["source"]
        or digest(path / "signal.npz") != cache["signal"]
    ):
        raise ValueError("Wrong pose bank")
    z = dict(np.load(path / "signal.npz"))
    op = sparse.load_npz(path / "limit.npz")
    t = time.monotonic()
    dest = path / ("basis-" + "-".join(str(s) for s in fractions) + ".npz")
    if record:
        body, rig = open_file(folder)
        body.modifiers["Sculpt detail"].levels = cache["level"]
        bank = collect(body, rig, [p for f in fractions for p in poses(f)], z["base"])
        a = []
        for frame in z["frames"]:
            bpy.context.scene.frame_set(int(frame))
            bpy.context.view_layer.update()
            a.append([k.value for k in drivers(body)])
        np.savez(dest, **bank, controls=a, parent=cache["source"])
    r = dict(np.load(dest))
    if r["parent"] != cache["source"]:
        raise ValueError("Check rig cache")
    natural = r["weights"]
    print(
        "basis",
        natural.shape,
        np.round(natural[: len(r["names"])].diagonal(), 4),
        flush=True,
    )
    stats = {}
    for radius in (0.001, 0.005, 0.01, 0.025):
        w = reduced(
            op, z["v"], z["cage"], z["base"], z["pivot"], z["parent"], 4, radius=radius
        )
        correction = adjustments(r, w)
        adjusted = z["unposed"] + np.einsum(
            "ij,jkn->ikn", r["controls"], correction, optimize=True
        )
        stats[str(radius)] = check(dict(z, unposed=adjusted), w)
        print(
            radius,
            np.round(
                np.percentile(np.linalg.norm(correction, axis=2) * 1000, [99, 100]), 3
            ),
            [
                (k, s["mm"][2], s["mm"][-1], s["over_one"])
                for k, s in stats[str(radius)].items()
                if k in ["17", "43", "97"]
            ],
            flush=True,
        )
    write(
        dest.with_suffix(".json"),
        dict(stats=stats, sha256=digest(dest), seconds=time.monotonic() - t),
    )
    print("elapsed", round(time.monotonic() - t, 3))


def prepare(body, rig, method, radius):
    from surface_bind import bind
    from harness.reduction import reduced

    start = time.monotonic()
    info = bind(body, rig)
    arm = body.modifiers["Deformation"]
    arm.show_viewport = False
    ref = mesh(body)
    arm.show_viewport = True
    w = reduced(
        info["op"],
        info["v"],
        info["cage"],
        ref,
        info["pivot"],
        info["parent"],
        4,
        radius=0.001 * radius,
    )
    changes = {}
    fractions = []
    if method in ("single", "arcs"):
        fractions = [1.0] if method == "single" else [0.36, 0.67, 1.0]
        bank = collect(body, rig, [p for f in fractions for p in poses(f)], ref)
        delta = adjustments(bank, w)
        changes = dict(zip(bank["names"], delta))
    elif method != "rest":
        raise ValueError("Invalid skin approximation")
    facts = dict(
        method=method,
        radius_mm=radius,
        fractions=fractions,
        seconds=round(time.monotonic() - start, 3),
        influences=np.bincount((w > 0).sum(1)).tolist(),
    )
    print("prepared", facts, flush=True)
    return dict(names=info["names"], weights=w, changes=changes, ref=ref, report=facts)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("--source", default="fixed4")
    cli.add_argument("--label", default="moment1")
    cli.add_argument("--fractions", type=float, nargs="+", default=[1.0])
    cli.add_argument("--record", action="store_true")
    args = cli.parse_args()
    evaluate(HOME / args.source, HOME / args.label, args.fractions, args.record)
