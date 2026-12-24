"""Sample the multiresolution facial controls in a reloaded working master.

Return actual material triangle indices for each level. All changes to the
loaded Blender scene are transient. Chart derivatives are a local linear model
and each new control must be measured again in the destination application.
"""

import numpy as np
from scipy import sparse
from target import HOME
from inspect_master import open_file, bpy
from multires import add_grid, mapping, refinement, array
from master import AXES
from harness.motion_guard import Site
from harness.elastic import limit_operator


class Readback:
    def __init__(self, src, label, patch, levels):
        self.body, rig = open_file(HOME / label)
        bpy.context.scene.frame_set(1)
        rig.animation_data.action = None
        for b in rig.pose.bones:
            b.matrix_basis.identity()
        self.body.data.shape_keys.animation_data.action = None
        self.keys = self.body.data.shape_keys.key_blocks
        self.mod = self.body.modifiers["Sculpt detail"]
        self.mod.uv_smooth = "NONE"
        if levels > self.mod.total_levels:
            raise ValueError("Check rig detail")
        add_grid(self.body.data)
        ids, sub = patch["idx"], patch["q"]
        q = original = np.load(src / "level0.npz")["q"]
        op = sparse.eye(len(ids), format="csr")
        self.charts = []
        self.activate([])
        for level in range(levels + 1):
            self.mod.levels = level
            mesh = self.mesh()
            if level:
                layer = np.load(src / f"level{level}.npz")
                refined = layer["q"]
                ids, sub, M = refinement(q, refined, ids, sub)
                q = refined
                op = M @ op
                S = limit_operator(sub, len(ids)) @ op
                order = mapping(mesh, original, q, level)
                inverse = np.empty_like(order)
                inverse[order] = np.arange(len(order))
                rows = inverse[ids]
            else:
                S = op
                rows = ids
            mesh.calc_loop_triangles()
            tri = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", tri.ravel())
            local = np.full(len(mesh.vertices), -1, dtype=np.int32)
            use = (
                np.bincount(sub.ravel(), minlength=len(ids))
                == np.bincount(q.ravel(), minlength=len(mesh.vertices))[ids]
            )
            local[rows[use]] = np.flatnonzero(use)
            t = local[tri]
            t = t[(t >= 0).all(1)]
            if not len(t):
                raise ValueError("Empty correspondence")
            rest = self.points(mesh, rows)
            self.charts.append((rows, Site(rest, S, t)))
            del mesh

    def mesh(self):
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        graph.update()
        return self.body.evaluated_get(graph).data

    def points(self, mesh, rows):
        return array(mesh)[rows] @ AXES * 1000

    def activate(self, names):
        for k in self.keys[1:]:
            if not k.name.startswith("Corrective "):
                k.value = float(
                    names.get(k.name, 0) if isinstance(names, dict) else k.name in names
                )

    def set_channel(self, name, delta):
        from master import axes, write_coords

        base = np.empty((len(self.keys[0].data), 3), dtype="f")
        self.keys[0].data.foreach_get("co", base.ravel())
        write_coords(self.keys[name].data, base + axes(delta))
        self.body.data.shape_keys.update_tag()
        self.body.data.update()

    def sites(self, names, motion):
        self.activate(names)
        result = []
        for i, (rows, site) in enumerate(self.charts):
            self.mod.levels = i
            measured = self.points(self.mesh(), rows) - site.rest
            bias = measured - site.operator @ motion
            if i == 0 and np.abs(bias).max() > 0.001:
                raise ValueError("Cage differs from source control")
            result.append(Site(site.rest, site.operator, site.triangles, bias))
        return result
