"""Match displayed skinned samples to the saved Blender master at the same frames."""

from target import HOME, read, write, digest
from inspect_master import open_file, evaluated
import argparse
import numpy as np
from scipy.spatial import cKDTree
from master import AXES


def compare(folder):
    states = read(folder / "webgl.json")
    runtime = read(folder / "runtime.json")
    if states["source"] != digest(folder / "Orla-E.glb") or runtime["source"] != digest(
        folder / "Orla-E.blend"
    ):
        raise ValueError("Check file lineage")
    body, rig = open_file(folder)
    body.modifiers["Sculpt detail"].levels = runtime["level"]
    result = {}
    frames = states["frames"]
    for k in sorted(frames, key=int):
        frame = int(k)
        state = frames[k]
        v = evaluated(frame, False)
        if frame == 1:
            tree = cKDTree(v)
            _, mapping = tree.query(
                np.concatenate(
                    [points for _, points in sorted(state["vertices"].items())]
                )
                * 1000
            )
        cloud = (
            np.concatenate([points for _, points in sorted(state["vertices"].items())])
            * 1000
        )
        residual = np.linalg.norm(v[mapping] - cloud, axis=1)
        joint = {
            name: np.linalg.norm(
                np.asarray(rig.matrix_world @ b.head) @ AXES
                - state["bones"][name if name in state["bones"] else name + "_1"]
            )
            * 1000
            for name, b in rig.pose.bones.items()
        }
        keys = body.data.shape_keys.key_blocks
        expr = {
            name: abs(weight - keys[name].value)
            for name, weight in state["weights"].items()
        }
        n = len(state["vertices"]["Master"])
        entry = dict(
            bone_max_mm=float(max(joint.values())),
            morph_max=float(max(expr.values())),
            samples=len(cloud),
            body_pct_mm=np.percentile(residual[:n], [50, 95, 99, 100])
            .round(6)
            .tolist(),
            error_max_mm=float(residual.max()),
            outlier=v[mapping[np.argmax(residual)]].round(1).tolist(),
        )
        result[k] = entry
        print(
            k,
            {
                name: round(a, 6) if isinstance(a, float) else a
                for name, a in entry.items()
            },
            flush=True,
        )
    write(folder / "roundtrip.json", dict(source=states["source"], frames=result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    args = cli.parse_args()
    compare(HOME / args.label)
