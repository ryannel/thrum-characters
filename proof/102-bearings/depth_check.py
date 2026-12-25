"""Measure ambiguity and recovery along a ray. Never infer camera accuracy from support."""

from time import monotonic
import argparse
from dataclasses import replace
import numpy as np
from correspond import REF, BASE, ORDER, checksum, write, valid, read
from inspection.ray_support import trace
from inspection.arch_bundle import archfit
from outline_run import calibration
from depth_inputs import read_split, mesh_split, estimated
from truth102 import Rig


def stats(v):
    x = np.asarray(v)
    x = x[np.isfinite(x)]
    return dict(
        n=int(len(x)),
        median=float(np.median(x)) if len(x) else None,
        p90=float(np.quantile(x, 0.9)) if len(x) else None,
    )


def support(t, profile):
    use = t.allowed & profile
    rows = use.any(1)
    first = use.argmax(1)
    last = len(t.z) - 1 - use[:, ::-1].argmax(1)
    return stats((t.z[last] - t.z[first])[rows])


def row(t, p):
    return dict(
        n=len(t.local),
        any_free=int(np.sum(~t.allowed.any(1))),
        enamel=support(t, t.material.all(0)),
        identity=support(t, t.same.sum(0) >= 2),
        directions=support(t, (t.cosine > 0).sum(0) >= 2),
        loose=support(t, (t.cosine > np.cos(np.deg2rad(25))).sum(0) >= 2),
        accepted=stats(p.span),
        gaps=int(np.sum(p.segments > 1)),
        inadmissible_midpoint=int(np.sum(p.valid & ~p.mid_supported)),
        corroboration={
            k: int(p.supporting[:, j].sum()) for j, k in enumerate(t.others)
        },
    )


def compared(t, p, rig, truth, k, measurements=None):
    """The selected depth never gets the true position or visibility as input."""
    a = row(t, p)
    x, y = t.local.T
    z = truth[k][y, x]
    world, f = rig.back(k, t.pixels)
    gt = rig.cams[k].project(world)[:, 2]
    base = (f >= 0) & (rig.part[f] == 5) & (np.abs(gt - z) < 0.01)
    vis = []
    for other in t.others:
        _, _, _, ok = rig.truth(k, other, t.pixels)
        vis.append(ok)
    vis = np.stack(vis, 1)
    ok = p.valid & base
    count = (vis & p.supporting).sum(1)
    a.update(
        confirmed=int(base.sum()),
        accessible=int((base & (vis.sum(1) >= 2)).sum()),
        correct_visibility=int((ok & (count >= 2)).sum()),
        any_hidden=int((ok & np.any(~vis & p.supporting, 1)).sum()),
        error=stats(abs(p.depth[ok] - gt[ok])),
        mid_error=stats(abs(p.midpoint[ok] - gt[ok])),
        miss1=int(np.sum(abs(p.depth[ok] - gt[ok]) > 1.0)),
        less1=int(np.sum(abs(p.depth[ok] - gt[ok]) <= 1.0)),
    )
    if measurements is not None:
        exact, fields = measurements
        raw = t.normals @ rig.cams[k].R.T
        ref = exact[k].normal[0, y, x]
        angle = np.rad2deg(np.arccos(np.clip((raw * ref).sum(-1), -1.0, 1.0)))
        mirror = np.rad2deg(np.arccos(np.clip((raw[0] * raw[1]).sum(-1), -1.0, 1.0)))
        direct = np.mean(fields[k][:, y, x], 0) - gt
        offset = stats(direct[base])["median"]
        a.update(
            angular=stats(angle[:, base]),
            repeat=stats(mirror[base]),
            direct_offset=offset,
            exact_shift=(
                stats(np.abs(direct[base] - offset)) if offset is not None else None
            ),
        )
    return a, gt, base, vis


def archive(out, name, t, p, **other):
    path = out / (name + ".npz")
    with path.open("xb") as f:
        np.savez_compressed(
            f,
            local=t.local,
            pixels=t.pixels,
            ids=t.labels,
            others=t.others,
            **vars(p),
            **other
        )
    return checksum(path)


def synthetic(out, mesh, true_depth, cams, pivot, asset, sensor):
    rig = Rig("clay2")
    if any(
        not np.allclose(rig.cams[k].project(pivot), cams[k].project(pivot))
        for k in ORDER
    ):
        raise ValueError("Check rig control")
    report = {}
    for tag in ["exact", "shift", "rename"] + (
        ["grin", "opposite", "close"] if sensor else []
    ):
        banks = mesh.copy()
        cal = cams.copy()
        readings = None
        stamps = {}
        if tag == "shift":
            c = cams["right45"]
            cal["right45"] = replace(c, center=c.center + [0.0, 25.0])
        elif tag == "rename":
            target = mesh["left"]
            banks["left"] = replace(
                target, ids=np.where(target.ids > 0, target.ids + 1, target.ids)
            )
        elif tag != "exact":
            banks, depth, stamps = estimated(mesh, cams, asset, tag)
            readings = (mesh, depth)
        data = {}
        for k in ORDER:
            t = trace(k, banks, cal, pivot)
            p = t.choose()
            values, gt, ok, vis = compared(t, p, rig, true_depth, k, readings)
            values["record"] = archive(
                out, tag + "_" + k, t, p, truth=gt, confirmed=ok, visible=vis
            )
            data[k] = values
            print(
                tag,
                k,
                values["accepted"]["n"],
                values["error"],
                values["correct_visibility"],
                flush=True,
            )
        report[tag] = dict(scores=data, readings=stamps)
    return report


def photos(out, bank, obs, cs):
    results = {}
    base = {}
    for tag in ("shared", "individual", "recorded"):
        cal = cs[tag]
        center = archfit(cal, obs)["M"]
        data = {}
        for k in ORDER:
            t = trace(k, bank, cal, center)
            p = t.choose()
            info = row(t, p)
            ref = cal[k].project(center)[2]
            relative = p.depth - ref
            xyz = cal[k].back(np.c_[t.pixels, p.depth])
            if tag == "shared":
                base[k] = (relative, xyz)
            else:
                x, y = base[k]
                info["depth_change"] = stats(abs(relative - x))
                info["position_change"] = stats(np.linalg.norm(xyz - y, axis=1))
            info["record"] = archive(
                out, tag + "_" + k, t, p, xyz=xyz, relative=relative
            )
            data[k] = info
            print(tag, k, info["accepted"], info.get("depth_change"), flush=True)
        results[tag] = dict(center=np.asarray(center).tolist(), scores=data)
    return results


def run(tag, sensor=False):
    begin = monotonic()
    out = BASE / valid(tag)
    out.mkdir()
    bank, obs, rgb, hashes = read_split()
    settings, cs = calibration("origin2")
    cams = cs["individual"]
    mesh, pivot, truth, sha = mesh_split(bank, cams)
    known = synthetic(out, mesh, truth, cams, pivot, sha, sensor)
    measured = photos(out, bank, obs, cs)
    sec = round(monotonic() - begin, 3)
    write(
        out / "depth.json",
        dict(
            known=known,
            photos=measured,
            inputs=hashes,
            reference=checksum(REF),
            asset=sha,
            calibration=settings["calibration"],
            seconds=sec,
        ),
    )
    print(tag, sec)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--sensor", action="store_true")
    run(**vars(cli.parse_args()))
