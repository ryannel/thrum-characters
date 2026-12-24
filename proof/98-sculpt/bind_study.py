"""Compare deformation approximations on samples withheld from the rest solve."""

import argparse
import time
import numpy as np
from scipy import sparse
from target import SUBJECT, HOME, write, read, digest
from inspect_master import bpy, open_file
from multires import get_mesh, array
from surface_bind import bind, read_weights, matrices
from harness.reduction import skin, sparse_top


def sample(body):
    mesh = get_mesh(body)
    try:
        return array(mesh)
    finally:
        bpy.data.meshes.remove(mesh)


def collect(folder, label, level, frames):
    t0 = time.monotonic()
    out = HOME / label
    out.mkdir(exist_ok=True, parents=True)
    body, rig = open_file(folder)
    bpy.context.scene.frame_set(1)
    body.modifiers["Sculpt detail"].levels = level
    arm = body.modifiers["Deformation"]
    if arm.use_deform_preserve_volume:
        raise ValueError("Check linear skinning")
    data = bind(body, rig)
    op = data.pop("op")
    sparse.save_npz(out / "limit.npz", op)
    fused = op @ data["cage"]
    names = data["names"]
    arm.show_viewport = False
    mesh = get_mesh(body)
    base = array(mesh)
    data["raw"] = read_weights(body, mesh, names)
    data["base"] = base
    tri = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tri.ravel())
    data["t"] = tri
    bpy.data.meshes.remove(mesh)
    arm.show_viewport = True
    print(
        "rest",
        np.bincount((fused > 1.0e-7).sum(1)),
        "weights vs limit",
        np.percentile(np.max(abs(fused - data["raw"]), axis=1), [50, 90, 99, 100]),
        "detail mm",
        np.percentile(
            np.linalg.norm(base - op @ data["v"], axis=1) * 1.0e3, [50, 90, 99, 100]
        ),
        flush=True,
    )
    targets = []
    unposed = []
    G = []
    for frame in frames:
        bpy.context.scene.frame_set(frame)
        targets.append(sample(body))
        G.append(matrices(body, rig, names))
        arm.show_viewport = False
        unposed.append(sample(body))
        arm.show_viewport = True
    data.update(
        G=np.array(G),
        unposed=np.array(unposed),
        targets=np.array(targets),
        frames=frames,
    )
    np.savez(out / "signal.npz", **data)
    write(
        out / "receipt.json",
        dict(
            source=digest(folder / SUBJECT.blend),
            level=level,
            frames=frames,
            signal=digest(out / "signal.npz"),
            operator=digest(out / "limit.npz"),
            seconds=time.monotonic() - t0,
        ),
    )
    print("collect", round(time.monotonic() - t0, 3), flush=True)


def check(record, w):
    out = {}
    for frame, A, u, tar in zip(
        record["frames"], record["G"], record["unposed"], record["targets"]
    ):
        estimate = skin(u, w, A)
        err = np.linalg.norm(estimate - tar, axis=1) * 1.0e3
        out[str(frame)] = dict(
            mm=np.percentile(err, [50, 95, 99, 99.9, 100]).round(6).tolist(),
            rms=round(float(np.mean(err**2) ** 0.5), 6),
            over_one=int((err > 1.0).sum()),
            worst=int(err.argmax()),
        )
    return out


def evaluate(folder, label, modes):
    out = HOME / label
    info = read(out / "receipt.json")
    if (
        info["source"] != digest(folder / SUBJECT.blend)
        or info["signal"] != digest(out / "signal.npz")
        or info["operator"] != digest(out / "limit.npz")
    ):
        raise ValueError("Check bind or pose cache")
    op = sparse.load_npz(out / "limit.npz")
    z = dict(np.load(out / "signal.npz"))
    results = {}
    for mode in modes:
        t = time.monotonic()
        if mode.startswith("raw"):
            w = z["raw"]
        elif mode.startswith("limit"):
            w = op @ z["cage"]
        else:
            from harness.reduction import reduced

            w = reduced(
                op,
                z["v"],
                z["cage"],
                z["base"],
                z["pivot"],
                z["parent"],
                4,
                radius=float(mode) * 0.001,
            )
        if mode.endswith("_4"):
            w = sparse_top(w, 4)
        secs = round(time.monotonic() - t, 4)
        stats = check(z, w)
        results[mode] = dict(times=secs, frames=stats)
        print(
            mode,
            secs,
            "s",
            [
                (k, s["mm"][2], s["mm"][-1], s["over_one"])
                for k, s in stats.items()
                if k in ["17", "43", "97"]
            ],
            flush=True,
        )
    write(out / "results.json", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", default="fixed4")
    cli.add_argument("--label", required=True)
    cli.add_argument("--collect", action="store_true")
    cli.add_argument("--modes", nargs="+", default=["raw", "raw_4", "limit", "limit_4"])
    cli.add_argument("--frames", nargs="+", type=int, default=[1, 17, 43, 71, 97])
    cli.add_argument("--level", type=int, default=1)
    args = cli.parse_args()
    if args.collect:
        collect(HOME / args.source, args.label, args.level, args.frames)
    evaluate(HOME / args.source, args.label, args.modes)
