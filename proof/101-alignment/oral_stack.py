"""Cache the actual performance surfaces and their editable subdivision stencils.
These frames accelerate offline iteration. Reopen each proposed Blender asset
to check the nonlinear response, animated triangulation, and unsampled times.
"""

import argparse
from time import monotonic
import numpy as np
from scipy import sparse
from target import read, write, HOME, SUBJECT
from cache100 import valid
from archive101 import CACHE
from inspection.records import checksum, signature
from perform import change
from articulation100 import arrangements
from conform import islands
from multires import mapping, get_mesh, add_grid, LABEL
from base import catmull
from harness.elastic import limit_operator
from inspection.contacts import Contacts, classify, by_type
from perform import setup
import bpy


def skin_operator(body, q0, lev):
    if lev == 0:
        return sparse.eye(q0.max() + 1, format="csr")
    mod = body.modifiers["Sculpt detail"]
    old = mod.uv_smooth
    if mod.levels != lev:
        raise ValueError("Check evaluated subdivision")
    q = q0
    pre = sparse.eye(q0.max() + 1, format="csr")
    for step in range(lev):
        op, q = catmull(pre.shape[0], q)
        pre = op @ pre
    pre = limit_operator(q, pre.shape[0]) @ pre
    active = body.data.uv_layers.active_index
    try:
        mod.uv_smooth = "NONE"
        add_grid(body.data)
        mesh = get_mesh(body)
        try:
            ids = mapping(mesh, q0, q, lev)
        finally:
            bpy.data.meshes.remove(mesh)
    finally:
        body.data.uv_layers.remove(body.data.uv_layers[LABEL])
        body.data.uv_layers.active_index = active
        mod.uv_smooth = old
        bpy.context.view_layer.update()
    return pre[ids].tocsr()


def identity(src):
    home = HOME / valid(src)
    asset = checksum(home / SUBJECT.blend)
    if read(home / "master.json")["sha256"] != asset:
        raise ValueError("Check rig")
    return dict(
        tag=src,
        sha=asset,
        recipe=checksum(home / "recipes.json"),
        blender=bpy.app.version_string,
    )


def build(master, folder, level, *, pose_source=arrangements):
    tick = monotonic()
    if level not in (0, 1, 2):
        raise ValueError("Check sample level")
    out = folder / f"l{level}"
    out.mkdir()
    folder = HOME / valid(master)
    rec = read(folder / "recipes.json")
    keys, _, _, t, r = setup(folder, level)
    q0, _, _ = islands()
    op = skin_operator(bpy.data.objects["Master"], q0, level)
    skin = op.shape[0]
    if np.any((t < skin) != (r[:, None] == 0)):
        raise ValueError("Check concatenation")
    states = list(pose_source([k.name for k in keys], rec, 4, True))
    if len(dict(states)) != len(states):
        raise ValueError("Duplicate sample")
    ix, tri = np.unique(t, return_inverse=True)
    tri = tri.reshape(-1, 3)
    ns = np.count_nonzero(ix < skin)
    op = op[ix[:ns]]
    poses = np.lib.format.open_memmap(
        out / "samples.npy", mode="w+", shape=(len(states), len(ix), 3), dtype="f"
    )
    bad = {}
    tree = None
    for i, (tag, state) in enumerate(states):
        p = change(keys, state)[ix].copy()
        poses[i] = p
        if tree is None:
            tree = Contacts(p, tri)
        pairs = classify(r, tree.pairs(p))[0]
        if len(pairs):
            bad[tag] = by_type(r, pairs)
        if i % 50 == 0:
            print(
                "sample", level, i, len(bad), round(monotonic() - tick, 2), flush=True
            )
    tree.close()
    poses.flush()
    np.savez(out / "mesh.npz", tri=tri, ix=ix, part=r)
    sparse.save_npz(out / "stencils.npz", op)
    h = {k: checksum(out / k) for k in ("samples.npy", "mesh.npz", "stencils.npz")}
    return dict(
        sha=h, seconds=round(monotonic() - tick, 2), failures=bad, states=states
    )


def run(tag, master="teeth2", levels=(0, 1, 2), *, pose_source=arrangements):
    if not levels or len(set(levels)) != len(levels):
        raise ValueError("Need distinct resolutions")
    out = CACHE / valid(tag)
    stamp = identity(master)
    out.mkdir()
    levels_out = {}
    for level in levels:
        entry = build(master, out, level, pose_source=pose_source)
        if entry["failures"]:
            raise ValueError(entry["failures"])
        if identity(master) != stamp:
            raise ValueError("Source changed")
        print(level, len(entry["states"]), entry["seconds"], flush=True)
        levels_out[str(level)] = entry
        write(out / "samples.json", dict(source=stamp, levels=levels_out))
    print(tag, "ready", list(levels_out), flush=True)


class Stack:
    def __init__(self, tag, master, level):
        folder = CACHE / valid(tag)
        details = read(folder / "samples.json")
        if identity(master) != details["source"]:
            raise ValueError("Stale sampled stack")
        block = details["levels"][str(level)]
        folder = folder / f"l{level}"
        for name in ("samples.npy", "mesh.npz", "stencils.npz"):
            if checksum(folder / name) != block["sha"][name]:
                raise ValueError("Changed stack")
        self.level = level
        self.op = sparse.load_npz(folder / "stencils.npz")
        with np.load(folder / "mesh.npz") as file:
            self.t = file["tri"]
            self.r = file["part"]
            self.ix = file["ix"]
        self.samples = np.load(folder / "samples.npy", mmap_mode="r")
        self.states = block["states"]
        if (
            len(self.samples) != len(self.states)
            or self.samples.shape[1] != len(self.ix)
            or self.t.max() >= len(self.ix)
            or self.op.shape[0] != len(np.unique(self.t[self.r == 0]))
            or block["failures"]
        ):
            raise ValueError("Check geometry receipt")
        self.tree = Contacts(self.samples[0], self.t)
        self.receipt = signature(block)

    def close(self):
        self.tree.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--master", default="teeth2")
    cli.add_argument("--levels", nargs="+", type=int, default=[0, 1, 2])
    run(**vars(cli.parse_args()))
