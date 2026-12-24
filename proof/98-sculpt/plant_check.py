"""Check the reopened sole during the main clip and exercise the separate toe hinge."""

import time
import argparse
import numpy as np
from scipy.spatial.transform import Rotation
from target import SUBJECT, HOME, digest, write
from inspect_master import evaluated, open_file, bpy
from harness.contact import crossings
from master import AXES
from studio import save, render, board
from quality import strains


def run(label, level=2, step=12):
    folder = HOME / label
    t = time.monotonic()
    body, rig = open_file(folder)
    mod = body.modifiers["Sculpt detail"]
    if not 0 <= level <= mod.total_levels or step < 1:
        raise ValueError("Check detail and step")
    mod.levels = level
    base, tri, r = evaluated(1)
    ids = np.flatnonzero(base[:, 1] < 143)
    inv = np.full(len(base), -1)
    inv[ids] = np.arange(len(ids))
    f = inv[tri[r == 0]]
    f = f[(f >= 0).all(1)]
    foot = base[ids]
    pads = np.flatnonzero(foot[:, 1] < (foot[:, 1].min() + 0.45))
    zones = {}
    for side, sign in [("Left", 1), ("Right", -1)]:
        for name, lo, hi in [
            ("Heel", -100, 49),
            ("Ball", 49, 147),
            ("Digits", 147, 330),
        ]:
            active = (foot[:, 0] * sign > 0) & (foot[:, 2] > lo) & (foot[:, 2] < hi)
            zones[side + name] = np.flatnonzero(active)
    timeline = []
    frames = sorted(set(range(1, 146, step)) | {1, 43, 97, 145})
    for frame in frames:
        p = evaluated(frame, False)[ids]
        d = p[pads] - foot[pads]
        full = np.linalg.norm(d, axis=1)
        timeline.append(
            dict(
                frame=frame,
                heights={k: round(float(p[i, 1].min()), 4) for k, i in zones.items()},
                drift_mm=np.percentile(full, [50, 99, 100]).round(4).tolist(),
                contacts=int(len(crossings(p * 0.001, f))),
            )
        )
    print(
        "drift",
        max(i["drift_mm"][2] for i in timeline),
        "ground",
        np.min([list(i["heights"].values()) for i in timeline]),
        flush=True,
    )
    # No world-space pin in this test. Rotate the hinge in the air and inspect
    # the actual skin. The modelled floor is irrelevant to this isolated arc.
    bpy.context.scene.frame_set(1)
    rig.animation_data.action = None
    from mathutils import Matrix

    def toe(angle):
        for side in ("Left", "Right"):
            k = side + "ToeBase"
            B = np.array(rig.data.bones[k].matrix_local.to_3x3())
            direction = (
                np.array(rig.data.bones[k].tail_local - rig.data.bones[k].head_local)
                @ AXES
            )
            transverse = np.cross([0, 1, 0], direction)
            R = Rotation.from_rotvec(
                transverse / np.linalg.norm(transverse) * np.deg2rad(angle)
            )
            p = rig.pose.bones[k]
            p.rotation_mode = "QUATERNION"
            p.rotation_quaternion = Matrix(
                B.T @ AXES @ R.as_matrix() @ AXES.T @ B
            ).to_quaternion()
        return evaluated(1, False)[ids]

    poses = []
    rows = []
    for a in [-49, -34, -18, 0, 14, 25, 36]:
        v = toe(a)
        lo, hi = strains(foot, v, f)
        contact = crossings(v * 0.001, f)
        motion = np.linalg.norm(v - foot, axis=1)
        poses.append(
            dict(
                angle=a,
                contacts=len(contact),
                minimum=float(lo.min()),
                maximum=float(hi.max()),
                motion_mm=float(motion.max()),
                heel_mm=float(motion[foot[:, 2] < 30].max()),
            )
        )
        if a in (-49, 0, 36):
            rows.append(
                [
                    render(
                        v,
                        f,
                        [93, 18, 139],
                        yaw=y,
                        pitch=p,
                        span=136,
                        light=lamp,
                        size=(540, 346),
                    )
                    for y, p, lamp in [(-52, 22, -49), (-84, -29, 41)]
                ]
            )
    if poses[0]["motion_mm"] < 14 or poses[3]["motion_mm"] > 0.01:
        raise ValueError("Invalid sampled motion")
    save(
        board(
            rows,
            ["Dorsal", "Plantar"],
            title="ORLA     /     E           •       Toe hinge     /     unloaded",
        ),
        folder / f"arc{level}.jpg",
    )
    write(
        folder / f"arc{level}.json",
        dict(
            source=digest(folder / SUBJECT.blend),
            timeline=timeline,
            poses=poses,
            level=level,
            seconds=time.monotonic() - t,
        ),
    )
    print(
        "contact pairs",
        [(i["angle"], i["contacts"]) for i in poses],
        "elapsed",
        time.monotonic() - t,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--level", type=int, default=2)
    cli.add_argument("--step", type=int, default=12)
    run(**vars(cli.parse_args()))
