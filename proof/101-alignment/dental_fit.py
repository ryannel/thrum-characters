"""Calibrate the fixed dental frame across cached actions, then reopen the rig."""

import argparse
from face_angles import recorded
from cast101 import sources
from registered import performance
from mouth import measured, GROUPS, CACHE
from inspection.records import checksum
from inspection.visibility import infer
from inspection.oral_checks import challenge
from harness.crowns import Border, estimate, placement
from installed import prepare
from cache100 import valid
from perform_views import Face
from canthus100 import shape
from master import AXES, axes, write_coords, select
from inspect_master import bpy, open_file
from mathutils import Matrix
from target import read, write, HOME, SUBJECT, digest
from conform import islands
from lip_rings import BOOTH
from base import ramp
from interior import components
from time import monotonic
from perform import change, setup
import numpy as np
from scipy.spatial.transform import Rotation


def apply_frame(rig, seam, offset, param):
    # Transform the rigid arch, the tongue and the joint at rest.
    phi = param[3]
    pivot = seam + np.array([0.0, -3.0, -6.0])
    R = Rotation.from_rotvec([phi, 0.0, 0.0]).as_matrix()

    def move(p):
        return placement(p, pivot, param)

    def points(block):
        return shape(block) @ AXES * 1.0e3 + offset

    def transform(block, w=1.0):
        v = points(block)
        write_coords(block, axes(0.001 * (v - offset + (move(v) - v) * w)))

    for name in ["Teeth", "Tongue", "Master"]:
        m = bpy.data.objects[name].data
        keys = m.shape_keys
        w = 1.0
        if name == "Master":
            q, _, isl = islands()
            b = np.array(BOOTH)
            v = points(keys.key_blocks[0].data)
            left = np.unique(q[isl == 1])
            xq, yq, zq = (v - seam).T
            w = (
                ramp(54.0, 27.0, abs(xq))
                * ramp(25.0, 3.0, yq)
                * ramp(-41.0, -15.0, yq)
                * ramp(-64.0, -30.0, zq)
            )
            w[left] = 1.0
            w[b[:, :3].ravel()] = 1.0
            w = w[:, None]
        if keys is not None:
            for k in keys.key_blocks:
                transform(k.data, w)
            write_coords(m.vertices, shape(keys.key_blocks[0].data))
            keys.update_tag()
        else:
            transform(m.vertices, w)
        m.update()
    select(rig)
    bpy.ops.object.mode_set(mode="EDIT")
    bone = rig.data.edit_bones["Jaw"]
    M = np.eye(4)
    M[:3, :3] = AXES @ R @ AXES.T
    M[:3, 3] = axes((move(offset) - offset) * 0.001)
    bone.transform(Matrix(M.tolist()))
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    return move


ACTIONS = ("smile", "bite", "aa", "labial", "ee")


def solve(master, records, source):
    spec, raw, _ = recorded(records)
    pivot = raw["limit"][[474, 493]].mean(0) + [0.0, -3.0, -6.0]
    src = CACHE / valid(source)
    entries = read(src / "probes.json")
    if (
        checksum(CACHE / valid(entries["model"]) / "receipt.json")
        != entries["calibration"]
    ):
        raise ValueError("Check calibration")
    if entries["actor"] != SUBJECT.stem.lower():
        raise ValueError("Actor mismatch")
    borders = []
    notes = {}
    v, t = None, None
    for k, pose in performance(master, ACTIONS, 1):
        ids, tri = np.unique(pose.tri[pose.part == 5], return_inverse=True)
        tri = tri.reshape(-1, 3)
        if v is None:
            v, t = pose.action[ids], tri
        if not np.array_equal(tri, t) or np.max(abs(pose.action[ids] - v)) > 0.002:
            raise ValueError("Upper teeth moved")
        for shot in sources([k], records):
            prob, sup, code = measured(src, entries, shot)
            g = {name: infer(prob, c, sup.shape, sup) for name, c in GROUPS.items()}
            row = notes[k + "/" + shot.bearing] = dict(image=shot.source, labels=code)
            check = challenge(
                shot.rgb, shot.plane.step, g["opening"].possible, g["enamel"].likely
            )
            tooth = g["upper_teeth"]
            area = float(tooth.core.sum() * shot.plane.step**2)
            row.update(
                area=area, split_dice=float(tooth.split_dice), conflict=check.status
            )
            if check.status == "failed" or area < 60 or tooth.split_dice < 0.58:
                row["fit"] = False
                continue
            row["fit"] = True
            borders.append(
                Border(
                    shot, tooth.core, tooth.likely, tooth.possible, g["opening"].likely
                )
            )
    params, trace = estimate(borders, v, t, pivot)
    print("readings", len(borders), len(notes), "frame", params)
    return params, dict(
        inputs=notes,
        source=source,
        records=records,
        calibration=entries["calibration"],
        fit=trace,
        pivot=pivot.tolist(),
    )


def fit(master, label, *, records="angles", source="headoral2"):
    tick = monotonic()
    cfg, path, out = prepare(master, label, "seat")
    param, receipt = solve(master, records, source)
    f = Face(master, records)
    if np.max(abs(f.seam + [0.0, -3.0, -6.0] - receipt["pivot"])) > 0.01:
        raise ValueError("Check common neutral frame")
    arch = np.unique(f.t[np.isin(f.r, [4, 5, 6])])
    movements = dict(rest={}, **{k: r["controls"] for k, r in f.rec["actions"].items()})
    src = {k: change(f.keys, r) + f.origin for k, r in movements.items()}
    seam, offset = f.seam, f.origin
    body, rig = open_file(path)
    move = apply_frame(rig, seam, offset, param)
    out.mkdir()
    bpy.context.preferences.filepaths.save_version = 0
    file = out / SUBJECT.blend
    bpy.ops.wm.save_as_mainfile(filepath=str(file), compress=True)
    sha = digest(file)
    write(out / "master.json", dict(sha256=sha, status="pending inspection"))
    keys, _, p0, t, r = setup(out, 0)
    checks = {}
    failed = []
    for k, row in movements.items():
        p = change(keys, row) + offset
        peak = float(np.abs(move(src[k][arch]) - p[arch]).max())
        hits = components(p, t, r)[0]
        checks[k] = dict(tissue_error_mm=peak, contacts=hits)
        if hits or peak > 0.03:
            failed.append(k)
        print(k, round(peak, 5), hits)
    receipt.update(
        parent=master,
        prior=cfg["sha256"],
        theta=param.tolist(),
        checks=checks,
        failures=failed,
        seconds=round(monotonic() - tick, 2),
    )
    if failed:
        write(out / "failure.json", receipt)
        raise ValueError("Failed endpoint checks: " + str(failed))
    write(out / "master.json", dict(cfg, seat=receipt, sha256=sha))
    write(out / "recipes.json", {**f.rec, "master": label})
    print(label, receipt["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("master")
    cli.add_argument("label")
    cli.add_argument("--records", default="angles")
    cli.add_argument("--source", default="headoral2")
    fit(**vars(cli.parse_args()))
