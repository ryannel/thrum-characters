"""Export an attributed, joint-driven face take with contact-aware sampling."""

import argparse
from time import monotonic
import numpy as np
from glb import Document
from cache100 import ROOT, valid, read, write, digest
from harness.articulated_clip import rigid, keys, one_hot
from inspection.contacts import Contacts, MATERIALS
from inspection.arch_contacts import Attachments
from inspection.projection import directions

OUT = ROOT / ".cache/review106"
PALETTE = [
    (0.48, 0.47, 0.45),
    (0.66, 0.65, 0.63),
    (0.15, 0.16, 0.16),
    (0.025, 0.025, 0.025),
    (0.66, 0.635, 0.55),
    (0.30, 0.27, 0.25),
    (0.35, 0.34, 0.32),
]


def inputs(tag):
    root = OUT / valid(tag)
    doc = read(root / "samples.json")
    if doc["mesh"] != digest(root / "mesh.npz") or doc["samples"] != digest(
        root / "samples.npy"
    ):
        raise ValueError("Check capture hashes")
    with np.load(root / "mesh.npz") as f:
        m = dict(f)
    stack = np.load(root / "samples.npy", mmap_mode="r")
    if (
        len(stack) != len(doc["frames"])
        or not np.array_equal(stack[0], m["neutral"])
        or any(
            z["contacts"] or z.get("subframe") or z["t"] != i / doc["steps"]
            for i, z in enumerate(doc["frames"])
        )
    ):
        raise ValueError("Reject invalid capture or live contact")
    return doc, m, stack


def plan(doc, m, stack, mode, tolerance):
    step = doc["steps"]
    if mode == "every":
        return np.arange(len(stack)), []
    if mode == "linear":
        return np.arange(0, len(stack), step), []
    if mode not in ("contact", "adaptive"):
        raise ValueError("Unknown sampling")
    arch = Attachments(m["side"], m["slot"], m["part"])
    with Contacts(m["neutral"], m["tri"]) as tree:

        def unsafe(i, j):
            if j - i == step:
                return doc["frames"][j]["linear"]
            if j == i + 1:
                return doc["frames"][j]["subframe"]
            return arch.groups(tree.pairs(stack[i], stack[j]))

        return keys(
            stack,
            step,
            m["soft"],
            unsafe,
            tolerance=tolerance if mode == "adaptive" else None,
        )


def run(tag, source="take1", mode="adaptive", tolerance=0.04, joint_samples=False):
    tick = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    doc, m, stack = inputs(source)
    chosen, splits = plan(doc, m, stack, mode, tolerance)
    if not 0 < tolerance <= 1.0:
        raise ValueError("Check replay tolerance")
    print(mode, len(chosen), len(splits), round(monotonic() - tick, 2), flush=True)
    names, org = doc["names"], m["origins"]
    v, t, r = m["neutral"], m["tri"], m["part"]
    jobs = {k: (org[i], None, names[0] if i else None) for i, k in enumerate(names)}
    d = Document(jobs, 0.0, 0.001, "Study106")
    del d.g["textures"], d.g["images"]
    d.g["asset"]["extras"] = dict(
        usage="Private geometry diagnostic. Coarse portrait, opaque eye fallback.",
        source=doc["file"],
    )
    times = (chosen / (doc["fps"] * doc["steps"])).astype("f")
    clock = d.acc(times, True)
    joint_keys = np.arange(len(stack)) if joint_samples else chosen
    joint_clock = (
        d.acc((joint_keys / (doc["fps"] * doc["steps"])).astype("f"), True)
        if joint_samples
        else clock
    )
    anim = dict(name="Delivery", channels=[], samplers=[])
    d.g["animations"] = [anim]

    def channel(node, path, values):
        i = len(anim["samplers"])
        anim["samplers"].append(
            dict(
                input=clock if path == "weights" else joint_clock,
                output=d.acc(values.astype("f")),
                interpolation="LINEAR",
            )
        )
        anim["channels"].append(dict(sampler=i, target=dict(node=node, path=path)))

    stats = {}
    for i, k in enumerate(names):
        ids = np.flatnonzero((m["joint"] == i) & ~m["soft"])
        y = stack[joint_keys[:, None], ids]
        if i == 0:
            if not np.all(y == v[ids]):
                raise ValueError("Motion on fixed upper arch")
            continue
        track = rigid(v[ids], y, org[i], org[0])
        channel(d.bones[k], "translation", track.xyz * 0.001)
        channel(d.bones[k], "rotation", track.xyzw)
        stats[k] = float(track.peak.max())

    n = directions(v, t)
    if np.min(np.linalg.norm(n, axis=1)) < 0.99999:
        raise ValueError("Invalid normal")
    channels = {}
    for i, (name, color) in enumerate(zip(MATERIALS, PALETTE, strict=True)):
        d.material(name, color, rough=0.30 if i in (1, 2, 3, 4) else 0.62)
        sub = t[r == i]
        ids, tri = np.unique(sub, return_inverse=True)
        tri = tri.reshape(-1, 3)
        w = np.zeros((len(ids), 4), dtype="f")
        w[:, 0] = 1.0
        j = np.zeros_like(w, dtype="H")
        j[:, 0] = m["joint"][ids]
        attr = dict(
            POSITION=d.acc(v[ids] * 0.001, True),
            NORMAL=d.acc(n[ids]),
            JOINTS_0=d.acc(j),
            WEIGHTS_0=d.acc(w),
            _SITE=d.acc(ids.astype("f")),
        )
        ix = d.acc(tri.ravel().astype("H" if len(ids) <= 65535 else "I"))
        prim = dict(attributes=attr, material=d.mat[name], indices=ix)
        entry = dict(name=name, primitives=[prim])
        node = d.add("nodes", dict(name=name, mesh=d.add("meshes", entry), skin=0))
        d.g["scenes"][0]["nodes"].append(node)
        info = dict(vertices=len(ids), triangles=len(tri), targets=0)
        if m["soft"][ids].any():
            if not m["soft"][ids].all():
                raise ValueError("Partially deformable group")
            Y = stack[chosen[:, None], ids]
            deltas = ((Y - v[ids]) * 0.001).astype("f")
            first, weight = one_hot(v[ids], deltas)
            if len(first):
                prim["targets"] = []
                for b in first:
                    dn = directions(Y[b], tri) - n[ids]
                    prim["targets"].append(
                        dict(POSITION=d.acc(deltas[b], True), NORMAL=d.acc(dn))
                    )
                entry.update(
                    weights=[0.0] * len(first),
                    extras=dict(targetNames=[f"Pose_{chosen[b]:04}" for b in first]),
                )
                channel(node, "weights", weight.ravel())
                info["targets"] = len(first)
        for block in (attr, *prim.get("targets", [])):
            for idx in block.values():
                d.g["bufferViews"][d.g["accessors"][idx]["bufferView"]][
                    "target"
                ] = 34962
        d.g["bufferViews"][d.g["accessors"][ix]["bufferView"]]["target"] = 34963
        channels[name] = info
    path = out / "portrait.glb"
    d.write(path)
    ledger = dict(
        source=source,
        take=digest(OUT / source / "samples.json"),
        mode=mode,
        tolerance=tolerance,
        keys=chosen.tolist(),
        joint_keys=joint_keys.tolist(),
        splits=splits,
        rigid=stats,
        parts=channels,
        clip=digest(path),
        bytes=path.stat().st_size,
        count=len(v),
        fps=doc["fps"],
        steps=doc["steps"],
        length=len(stack),
        seconds=round(monotonic() - tick, 2),
    )
    write(out / "export.json", ledger)
    print(
        tag,
        stats,
        len(chosen),
        [a["targets"] for a in channels.values()],
        ledger["bytes"],
        ledger["seconds"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--source", default="take1")
    cli.add_argument(
        "--mode", choices=["linear", "every", "contact", "adaptive"], default="adaptive"
    )
    cli.add_argument("--tolerance", type=float, default=0.04)
    cli.add_argument(
        "--joint-samples",
        action="store_true",
        help="Keep a separate full-rate joint clock. Use for the final adaptive comparison.",
    )
    run(**vars(cli.parse_args()))
