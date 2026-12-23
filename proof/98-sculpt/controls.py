"""Record the anatomical control differentials in open stance, relative to their own basis."""

from target import HOME, read, write, digest
from master import AXES, reset_scene
from bind import load
from base import T
import bpy
import numpy as np


def capture():
    dest = HOME / "lenses"
    fit, x = load()
    st = fit.stance(x)
    body, rig = reset_scene()
    rot, t = st.matrices()["Head"]
    sets = {}
    for o in (body, bpy.data.objects["Teeth"], bpy.data.objects["Tongue"]):
        keys = o.data.shape_keys.key_blocks

        def coordinates(k):
            a = np.empty((len(k.data), 3), "f")
            k.data.foreach_get("co", a.ravel())
            return a @ AXES

        basis = coordinates(keys[0])
        sets[o.name + "__base"] = basis
        for k in keys[1:]:
            sets[o.name + "__" + k.name] = (coordinates(k) - basis) @ rot.T
    np.savez_compressed(dest / "controls.npz", **sets)
    write(
        dest / "controls.json",
        dict(
            source=digest(T / "master.blend"),
            data=digest(dest / "controls.npz"),
            pose=digest(HOME / "parametric/shape.json"),
        ),
    )
    print("control arrays", len(sets))


def bank(key="Master"):
    dest = HOME / "lenses"
    info = read(dest / "controls.json")
    if (
        info["source"] != digest(T / "master.blend")
        or info["data"] != digest(dest / "controls.npz")
        or info["pose"] != digest(HOME / "parametric/shape.json")
    ):
        raise ValueError("Stale shape keys")
    with np.load(dest / "controls.npz") as data:
        return {
            k.split("__", 1)[1]: data[k]
            for k in data.files
            if k.startswith(key + "__") and not k.endswith("__base")
        }


if __name__ == "__main__":
    capture()
