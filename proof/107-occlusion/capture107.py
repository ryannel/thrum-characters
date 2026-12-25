"""Cache the original treatment and known scene in the same sampling frame."""

from dataclasses import asdict
import argparse
from time import monotonic
import numpy as np
from neutral104 import load, ORDER, IMAGES
from predict104 import package
from depth_inputs import read_split, mesh_split, estimated, readings, photographs, REF
from registered import performance
from inspection.crown_address import crown_ids
from cache100 import ROOT, valid, write, read, digest
from inspection.records import signature

OUT = ROOT / ".cache/review107"
LENSES = [
    "individual",
    "recorded",
    "cam_inspect1c7",
    "cam_inspect1c1",
    "topcam_inspect1c7",
]


def pack_pose(out, pose):
    g = pose.part == 8
    u = pose.part == 5
    mag = np.linalg.norm(pose.action - pose.neutral, axis=1)
    still = mag < 0.005
    if np.any(np.ptp(still[pose.tri[g]].astype(int), axis=1)) or not np.all(
        still[pose.tri[u]]
    ):
        raise ValueError("Check upper arch motion")
    upper = u | (g & still[pose.tri[:, 0]])
    slots = crown_ids(pose)
    if set(slots[upper]) != set(range(-7, 8)):
        raise ValueError("Incomplete upper arch")
    local, sub = np.unique(pose.tri[upper], return_inverse=True)
    file = out / (pose.tag + ".npz")
    np.savez_compressed(
        file,
        neutral=pose.neutral,
        action=pose.action,
        part=pose.part,
        tri=pose.tri,
        slot=slots,
        upper=upper,
        points=local,
        t=sub.reshape(-1, 3),
        global_index=pose.source_indices,
    )
    return dict(
        master=pose.sha, file=digest(file), controls=pose.recipe, level=pose.level
    )


def cameras(state):
    return {
        k: {
            name: (v.tolist() if isinstance(v, np.ndarray) else v)
            for name, v in asdict(c).items()
        }
        for k, c in state.cameras.items()
    }


def run(tag):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    images, seams, rgb, meta = read_split()
    net = read(IMAGES / "sourcegeo1/network.json")
    cap, _, shots = readings(net["capture"])
    if cap["split"] != "fit":
        raise ValueError("Use training views only")
    frames = photographs(net, read(REF)["pairs"], shots)
    print(tag, "observations", round(monotonic() - start, 2), flush=True)
    session = load("photo")
    poses = {session.mesh.tag: pack_pose(out, session.mesh)}
    lenses = {}
    for name in LENSES:
        hyp = package(name, session)
        lenses[name] = dict(cameras=cameras(hyp), source=hyp.path)
    for name in ["rimclean1", "contour3"]:
        _, pose = next(performance(name, ["smile"], 2))
        poses[name] = pack_pose(out, pose)
    truth = session.starts["individual"]
    bench, center, depth, sha = mesh_split(images, truth)
    if sha != poses["contour3"]["master"]:
        raise ValueError("Wrong known subject")
    instr, depths, field = estimated(bench, truth, sha)
    observations = {}
    for k in ORDER:
        a, b = images[k], bench[k]
        row = frames["smile_" + k]
        if (
            row["step"] != 0.16
            or not np.array_equal(a.affine, row["affine"])
            or not np.array_equal(row["rgb"], rgb[k])
            or not np.array_equal(a.affine, b.affine)
        ):
            raise ValueError("Different image grid")
        f = out / (k + ".npz")
        codes = np.array(row["ids"])
        m = shots["smile_" + k][1]
        bundle = {
            k + "_" + mode: getattr(q, mode)
            for k, q in m.items()
            for mode in ("core", "possible", "likely")
        }
        np.savez_compressed(
            f,
            affine=a.affine,
            rgb=rgb[k],
            mask=a.mask,
            ids=a.ids,
            void=a.void,
            normal=a.normal.astype("f"),
            known=b.mask,
            known_ids=b.ids,
            known_void=b.void,
            known_normal=b.normal[0].astype("f"),
            known_z=depth[k].astype("f"),
            sensor=instr[k].normal.astype("f"),
            sensor_z=depths[k].astype("f"),
            labels=codes,
            instances=row["likely"],
            safe=row["core"],
            possible=row["possible"],
            **bundle
        )
        observations[k] = dict(grid=digest(f), **meta[k], sensors=field[k])
        print(
            k,
            int(a.mask.sum()),
            int((a.void & (a.ids != 0)).sum()),
            int(b.mask.sum()),
            flush=True,
        )
    pins = dict(
        session=session.meta,
        poses=poses,
        lenses=lenses,
        observations=observations,
        network=digest(IMAGES / "sourcegeo1/network.json"),
        frame=digest(REF),
        order=ORDER,
        truth="individual",
        step=0.16,
        center=center.tolist(),
    )
    write(
        out / "inputs.json",
        dict(**pins, seal=signature(pins), seconds=round(monotonic() - start, 2)),
    )
    print(tag, signature(pins)[:8], round(monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    run(**vars(cli.parse_args()))
