"""Offline preparation of artist and statistical priors. Ignore embedded scripts."""

from io import BytesIO
from zipfile import ZipFile
import numpy as np
from library import ASSETS, main


def array_blends():
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    names = ["GEO-body_" + s + "_realistic" for s in ("male", "female")]
    with bpy.data.libraries.load(str(ASSETS / "human-base.blend"), link=False) as (
        _,
        data,
    ):
        data.objects = names
    for ob, sex in zip(data.objects, ("male", "female")):
        bpy.context.collection.objects.link(ob)
        modifier = ob.modifiers[0]
        layers = {}
        for level in [0, 1, 2, 3]:
            modifier.levels = level
            graph = bpy.context.evaluated_depsgraph_get()
            mesh = ob.evaluated_get(graph).data
            v = np.zeros(len(mesh.vertices) * 3, "f")
            mesh.vertices.foreach_get("co", v)
            f = np.zeros(len(mesh.loops), "i4")
            mesh.loops.foreach_get("vertex_index", f)
            mesh.calc_loop_triangles()
            tri = np.empty(3 * len(mesh.loop_triangles), "i4")
            mesh.loop_triangles.foreach_get("vertices", tri)
            layers["t" + str(level)] = tri.reshape(-1, 3)
            co = v.reshape(-1, 3)[:, [0, 2, 1]] * [1, 1, -1]
            co -= np.array([np.median(co[:, 0]), co[:, 1].min(), 0])
            layers["v" + str(level)] = co.astype("f")
            if len(f) == 4 * len(mesh.polygons):
                layers["q" + str(level)] = f.reshape(-1, 4)
        print(
            sex, [a.shape[0] for a in layers.values()], co.min(0), co.max(0), flush=True
        )
        np.savez(ASSETS / ("studio-" + sex + ".npz"), **layers)


def rigs():
    with ZipFile(ASSETS / "mhr-assets-v1-lod0.zip") as outer:
        print(outer.read("LICENSE.txt").strip()[:50])
        # Stream past the dense 2.65 GB corrective matrix without materializing it.
        with outer.open("lod0.npz") as fd:

            keep = {}
            with ZipFile(fd) as inner:
                for key in inner.namelist():
                    if "corrective" in key:
                        continue
                    keep[key.split(".")[0]] = np.load(
                        BytesIO(inner.read(key)), allow_pickle=False
                    )
            np.savez(ASSETS / "mhr.npz", **keep)
    with ZipFile(ASSETS / "mhr-assets-v1-common.zip") as outer:
        (ASSETS / "rig.npz").write_bytes(outer.read("rig.npz"))
    s = np.load(ASSETS / "SOMA_neutral.npz")
    print(
        "SOMA", s["mean"].min(0), s["mean"].max(0), str(s["metadata"])[:280], flush=True
    )


if __name__ == "__main__":
    main()
    rigs()
    array_blends()
