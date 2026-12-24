"""Audit a clothing allowance after Blender reload. All input masters stay read-only."""

import argparse
from pathlib import Path
import sys
import time

from cache100 import ROOT, STORE, REVIEW, read, write, digest, valid

sys.path.insert(0, str(ROOT / "proof/98-sculpt"))
from inspect_master import open_file
from master import AXES
from target import HOME, SUBJECT
from multires import add_grid, mapping, get_mesh, array
from harness.clearance import chest, limit_operator
from harness.space import BodySpace, BODY
from harness.surface import ratio, body_quads
from harness.elastic import all_halves
from harness.contact import crossings
from base import triangles, catmull
from studio import save, board, render
import bpy
import numpy as np


def transfer():
    # Varied procedural adults. These are engineering checks, not subject holdouts.
    q = body_quads()
    L = limit_operator(q, BODY)
    summary = {}
    for frame, years, h, mass, tone in [
        ("female", 27, 1.56, 0.0, 0.0),
        ("female", 61, 1.67, 0.5, 0.1),
        ("male", 30, 1.86, 0.1, 0.7),
        ("male", 75, 1.72, 0.0, 0.0),
    ]:
        s = BodySpace(dict(frame=frame, years=years, height=h))
        mix = np.zeros(s.n)
        mix[:2] = [mass, tone]
        v = s.geometry(mix)[:BODY]
        controls = chest(v, q)
        summary[frame + str(years)] = dict(
            height=h,
            mass=mass,
            tone=tone,
            projected=[c.height(L @ v) for c in controls],
            lower_area=[c.area for c in controls],
            response=[c.height(L @ c.change) for c in controls],
            extent=[c.bound for c in controls],
        )
    return summary


def test(path, level, tag):
    body, rig = open_file(path)
    q = body_quads()
    v = array(body.data) @ AXES
    controls = chest(v, q)
    keys = body.data.shape_keys.key_blocks
    for control in controls:
        k = keys[control.name]
        if abs(k.value) > 1e-6 or abs(k.slider_max - control.bound) > 0.011:
            raise ValueError("Check limits or neutral")
    body.modifiers["Sculpt detail"].levels = level
    body.modifiers["Sculpt detail"].uv_smooth = "NONE"
    add_grid(body.data)
    quad = q
    n = len(v)
    for i in range(level):
        S, quad = catmull(n, quad)
        n = S.shape[0]
    bpy.context.scene.frame_set(1)
    mesh = get_mesh(body)
    order = np.argsort(mapping(mesh, q, quad, level))
    bpy.data.meshes.remove(mesh)
    tri = triangles(quad)

    def sample(t, u):
        for c, amount in zip(controls, (t, u)):
            keys[c.name].value = float(amount)
        mesh = get_mesh(body)
        result = array(mesh)[order] @ AXES
        bpy.data.meshes.remove(mesh)
        return result

    data = []
    previews = []
    for frame, angle, light in [
        (1, -18, -47),
        (42, 71, 48),
        (95, -63, -28),
        (104, 144, -53),
    ]:
        bpy.context.scene.frame_set(frame)
        orig = sample(0, 0)
        a, b = [min(1.0, c.bound) for c in controls]
        checks = []
        for t, u in [(a, 0), (0, b), (-a, -b), (a, b), (0, 0)]:
            p = sample(t, u)
            gap = p - orig
            d = np.linalg.norm(gap, axis=1) * 1000
            active = (d[quad] > 0.0001).any(axis=1)
            lower = 1.0
            collisions = 0
            if active.any():
                lower = float(ratio(orig, p, all_halves(quad[active])).min())
                bad = crossings(p, tri)
                if len(bad):
                    collisions = int(np.any(np.tile(active, 2)[bad], axis=1).sum())
            row = dict(
                command=[t, u],
                response=[c.height(gap) for c in controls],
                lower_area=lower,
                active_contacts=collisions,
                max_mm=float(d.max()),
            )
            if frame == 1 and max(abs(np.asarray(row["response"]) - [t, u])) > 0.2:
                raise ValueError(f"Uncalibrated range on reload {row}")
            if t == u == 0 and d.max() > 0.005 or lower < 0.28 or collisions:
                raise ValueError(f"Unstable change {frame} {row}")
            checks.append(row)
        data.append(dict(frame=frame, samples=checks))
        print(frame, checks[3], flush=True)
        previews.append(
            render(
                p * 1000,
                tri,
                [0, 840, 53],
                span=2010,
                size=(382, 641),
                yaw=angle,
                pitch=2,
                light=light,
            )
        )
    save(
        board(
            [previews],
            ["Rest", "Reach", "Bend", "Return"],
            f"{SUBJECT.title}   /   Cloth adjustment reset   ·   Reloaded cage and detail",
        ),
        REVIEW / (tag + ".jpg"),
        1420,
    )
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("label")
    cli.add_argument("--trial", action="store_true")
    cli.add_argument("--level", type=int, choices=(1, 2), default=2)
    a = cli.parse_args()
    valid(a.label.lower())
    base = (STORE if a.trial else HOME) / a.label
    tag = "contact_" + a.label
    records = dict(
        master=digest(base / SUBJECT.blend),
        level=a.level,
        procedural=transfer(),
        reloaded=test(base, a.level, tag),
    )
    write(REVIEW / (tag + ".json"), records)
