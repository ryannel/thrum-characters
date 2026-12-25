"""Record dense motion including broken inputs for diagnosis.

Unlike a clean fitting stack, a diagnostic recording is allowed to contain
crossings. It has a separate location, manifest name and verification path.
"""

from functools import partial
from time import monotonic
import argparse
from aperture_stack import relevant
from oral_stack import build, identity
from mouth103 import OUT, valid, write, read, checksum
from inspection.records import signature
from inspection.contacts import Contacts
from scipy import sparse
import numpy as np


def run(
    tag, master="travel1", levels=(0, 1, 2), ticks=12, paths=("sad/smile",), samples=50
):
    if not levels or len(set(levels)) != len(levels):
        raise ValueError("Check resolutions")
    out = OUT / valid(tag)
    stamp = identity(master)
    out.mkdir()
    args = dict(ticks=ticks, paths=list(paths), samples=samples)
    source = partial(relevant, **args)
    blocks = {}
    tick = monotonic()
    for level in levels:
        entry = build(master, out, level, pose_source=source)
        if identity(master) != stamp:
            raise ValueError("Source changed")
        print(
            level, len(entry["states"]), entry["seconds"], entry["failures"], flush=True
        )
        blocks[str(level)] = entry
        write(
            out / "diagnostic.json",
            dict(
                source=stamp,
                args=args,
                levels=blocks,
                seconds=round(monotonic() - tick, 2),
            ),
        )
    print(tag, "recorded", list(blocks), flush=True)


class Recording:
    """A read-only sequence verified against a known clean stack of the same rig."""

    def __init__(self, tag, master, base):
        folder = OUT / valid(tag)
        details = read(folder / "diagnostic.json")
        if identity(master) != details["source"]:
            raise ValueError("Changed source")
        self.level = base.level
        block = details["levels"][str(self.level)]
        root = folder / f"l{self.level}"
        for f in ("samples.npy", "mesh.npz", "stencils.npz"):
            if checksum(root / f) != block["sha"][f]:
                raise ValueError("Changed sequence")
        with np.load(root / "mesh.npz", allow_pickle=False) as data:
            for k, v in (("tri", base.t), ("ix", base.ix), ("part", base.r)):
                if not np.array_equal(v, data[k]):
                    raise ValueError("Changed mesh")
        if (sparse.load_npz(root / "stencils.npz") != base.op).nnz:
            raise ValueError("Changed stencils")
        self.op, self.t, self.r = base.op, base.t, base.r
        self.states = block["states"]
        self.bad = block["failures"]
        self.receipt = signature(block)
        self.samples = np.load(root / "samples.npy", mmap_mode="r")
        if self.samples.shape != (len(self.states), len(base.ix), 3) or len(
            dict(self.states)
        ) != len(self.states):
            raise ValueError("Check recording")
        self.index = {k: j for j, (k, state) in enumerate(self.states)}
        for j, (k, state) in enumerate(base.states):
            if k not in self.index:
                raise ValueError("Missing protected sample")
            i = self.index[k]
            if (
                self.states[i][1] != state
                or k in self.bad
                or np.max(abs(self.samples[i] - base.samples[j])) > 0.002
            ):
                raise ValueError("Changed protected sample")
        self.tree = Contacts(self.samples[0], self.t)

    def close(self):
        self.tree.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--master", default="travel1")
    cli.add_argument("--levels", nargs="+", type=int, default=[0, 1, 2])
    cli.add_argument("--ticks", type=int, default=12)
    cli.add_argument("--paths", nargs="*", default=["sad/smile"])
    cli.add_argument("--samples", type=int, default=50)
    run(**vars(cli.parse_args()))
