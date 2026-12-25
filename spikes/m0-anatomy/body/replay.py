"""Blender-only measurement path. All observed poses come from reopened files."""

from __future__ import annotations

import json

import bpy
import numpy as np

from .inputs import OUT, Source, Y_TO_Z
from .rig import Skeleton, norm


def vertices(mesh):
    data = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", data)
    return data.reshape(-1, 3) @ Y_TO_Z


class Replay:
    def __init__(self, name):
        self.name = name
        self.meta = json.loads((OUT / f"{name}.json").read_text())
        bpy.ops.wm.open_mainfile(filepath=str(OUT / f"{name}.blend"), load_ui=False, use_scripts=False)
        self.body, self.arm = bpy.data.objects["Body"], bpy.data.objects["Deform"]
        if bpy.data.texts or len(bpy.data.objects) != 2:
            raise ValueError(f"{name} must be a two-object file without embedded scripts")
        skin = self.body.modifiers[0]
        if skin.type != "ARMATURE" or skin.object != self.arm or skin.use_deform_preserve_volume:
            raise ValueError("Unexpected armature stack")
        mesh = self.body.data
        names = tuple(self.meta["parents"])
        bones = self.arm.data.bones
        if [b.name for b in self.body.vertex_groups] != list(names):
            raise ValueError("Wrong order of vertex groups")
        for bone in bones:
            parent = bone.parent.name if bone.parent else None
            if (bone.bbone_segments != 1 or not bone.use_deform or
                    parent != self.meta["parents"][bone.name]):
                raise ValueError("Deform hierarchy changed")
        uv = np.empty(len(mesh.loops) * 2, dtype=np.float32)
        mesh.uv_layers.active.data.foreach_get("uv", uv)
        if not ((uv >= 0.) & (uv <= 1.)).all() or len(mesh.uv_layers) != 1:
            raise ValueError("UV atlas out of bounds")
        candidate, build = name.split("_")
        source = Source(candidate, build, vertices(mesh), [p.vertices[:] for p in mesh.polygons],
                        uv.reshape(-1, 2), {}, self.meta["settings"])
        weights = np.zeros((len(source.v), len(names)))
        for v in mesh.vertices:
            for g in v.groups:
                weights[v.index, g.group] = g.weight
        if (np.max(np.abs(weights.sum(1) - 1.)) > 1e-6 or np.count_nonzero(weights, axis=1).max() > 4
                or np.min(weights) < 0):
            raise ValueError("Corrupt four-weight skin")
        self.rig = Skeleton(
            source,
            {k: np.array(bones[k].head_local[:]) @ Y_TO_Z for k in names},
            {k: np.array(bones[k].tail_local[:]) @ Y_TO_Z for k in names},
            self.meta["parents"], weights, names,
        )
        self.seat = self.meta["response"]["stool"]
        self.tri = np.array([t.vertices[:] for t in mesh.loop_triangles], dtype=np.int32)

    def evaluate(self, frame):
        bpy.context.scene.frame_set(int(frame), subframe=frame - int(frame))
        deps = bpy.context.evaluated_depsgraph_get()
        body = self.body.evaluated_get(deps)
        v = vertices(body.data)
        if not np.isfinite(v).all() or v.shape != self.rig.source.v.shape:
            raise ValueError("Unexpected evaluated surface")
        return v

    def pivots(self):
        return {k: np.array(self.arm.pose.bones[k].head[:]) @ Y_TO_Z for k in self.rig.names}


def regions(rig, t):
    """Exclusive canonical IDs. No prefix inference in the verifier."""
    v = rig.source.v
    xyz = v[t].mean(1)
    y = xyz[:, 1] / rig.h
    labels = np.full(len(t), "body", dtype="U8")
    labels[y < .455] = "leg"
    labels[y < .100] = "foot"
    labels[(y >= .455) & (y < .600)] = "hip"
    labels[y >= .635] = "torso"
    labels[y >= .819] = "neck"
    labels[y >= .866] = "face"
    for group, target in (("Arm", "arm"), ("Hand", "hand")):
        mass = rig.weights[:, [i for i, n in enumerate(rig.names) if group in n]].sum(1)
        labels[mass[t].mean(1) >= .42] = target
    for side in ("Left", "Right"):
        inside = norm(xyz - rig.j[side + "Arm"]) < rig.h * .108
        labels[inside & (np.abs(xyz[:, 0]) > rig.h * .039) & (y < .845)] = "shoulder"
    return {str(k): t[labels == k] for k in np.unique(labels)}
