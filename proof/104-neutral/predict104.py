"""Anatomical projections for camera and shape hypotheses, before authoring a rig.

Carry a neutral field into a smile without fitting any smile measurements.
Transport each dental row and globe rigidly. Treat all errors on these as
predictions. No pose-dependent translation of an eye or upper dental row.
"""

import argparse
from dataclasses import dataclass
from time import monotonic
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from neutral104 import (
    read,
    write,
    OUT,
    IMAGES,
    valid,
    checksum,
    load,
    Lens,
    Plane,
    draw,
    ORDER,
)
from harness.head_frame import Field
from inspection.crown_address import crown_ids
from inspection import pupil_anchor
from pupil_check import inspect, plate
from depth_inputs import read_split
from raster import raster
from harness.stage import invert, apply
from plates import label, clay, BG, INK, MINT


@dataclass
class State:
    cameras: dict
    neutral: np.ndarray
    action: np.ndarray
    path: dict


def rigid(src, dst):
    pivot, goal = src.mean(0), dst.mean(0)
    u, s, vt = np.linalg.svd((src - pivot).T @ (dst - goal))
    R = u @ vt
    if np.linalg.det(R) < 0.999 or s[-1] < 1.0e-6:
        raise ValueError("Check orientation of attachment")
    return R, goal - pivot @ R


def carry(pose, field, x):
    rest = pose.neutral
    desired = rest + field.evaluate(rest) @ x
    final = desired.copy()
    active = pose.action + field.evaluate(pose.action) @ x
    part, tri = pose.part, pose.tri

    def ix(mask):
        return np.unique(tri[mask])

    eyes = ix((part >= 2) & (part <= 4))
    gums = ix(part == 8)
    upper, lower = [ix(part == k) for k in (5, 6)]
    gumshift = np.linalg.norm(pose.action[gums] - rest[gums], axis=1)
    if np.max(np.linalg.norm(pose.action[upper] - rest[upper], axis=1)) > 0.005:
        raise ValueError("Nonstationary maxilla")
    groups = {
        "left": eyes[rest[eyes, 0] > 0],
        "right": eyes[rest[eyes, 0] <= 0],
        "upper": np.r_[upper, gums[gumshift < 0.005]],
        "lower": np.r_[lower, gums[gumshift >= 0.005]],
    }
    if sum(map(len, groups.values())) != len(ix(np.isin(part, [2, 3, 4, 5, 6, 8]))):
        raise ValueError("Check rigid parts")
    details = {}
    for k, i in groups.items():
        R, t = rigid(rest[i], desired[i])
        final[i] = rest[i] @ R + t
        active[i] = pose.action[i] @ R + t
        details[k] = dict(
            displacement=(final[i] - rest[i]).mean(0).tolist(),
            rotation_deg=Rotation.from_matrix(R.T).as_rotvec(degrees=True).tolist(),
            nonrigid_p90=float(
                np.percentile(np.linalg.norm(final[i] - desired[i], axis=1), 90)
            ),
        )
    return final, active, details


def common_frame(session, src, region):
    from inspection.frame_change import Alignment

    rest = session.mesh.neutral
    ix = np.unique(session.mesh.tri[session.mesh.part == 1])
    y = rest[ix, 1] - session.anchor[1]
    sel = ix[y > dict(head=-40.0, skull=75.0)[region]]
    transform = Alignment.match(src.neutral[sel], rest[sel])
    sample = np.vstack([src.neutral, src.action])
    for c in src.cameras.values():
        transform.verify(c, sample)
    cameras = {k: transform.change(c) for k, c in src.cameras.items()}
    new = transform.apply(src.neutral)
    info = dict(
        width=len(sel),
        region=region,
        scale=transform.scale,
        rotation=transform.rotation.tolist(),
        shift=transform.shift.tolist(),
        rms=float(np.sqrt(np.mean(np.sum((new[sel] - rest[sel]) ** 2, 1)))),
    )
    return State(
        cameras, new, transform.apply(src.action), dict(placed=src.path, alignment=info)
    )


def package(tag, session):
    valid(tag)
    if tag.startswith(("cam_", "form_", "topcam_", "topform_")):
        factor, trial = tag.split("_", 1)
        if trial in session.starts or not trial.isalnum():
            raise ValueError("Check ablation name")
        src = common_frame(
            session,
            package(trial, session),
            "skull" if factor.startswith("top") else "head",
        )
        prior = package("recorded", session)
        camera, shape = (src, prior) if factor.endswith("cam") else (prior, src)
        return State(
            camera.cameras,
            shape.neutral,
            shape.action,
            dict(factor=factor, lens=camera.path, body=shape.path),
        )
    if tag.startswith(("lens_", "body_")):
        factor, trial = tag.split("_", 1)
        if trial.startswith(("body_", "lens_")) or trial in session.starts:
            raise ValueError("Check ablation name")
        src = package(trial, session)
        basis = package("recorded", session)
        camera, shape = (src, basis) if factor == "lens" else (basis, src)
        return State(
            camera.cameras,
            shape.neutral,
            shape.action,
            dict(factor=factor, lens=camera.path, body=shape.path),
        )
    if tag in session.starts:
        return State(
            session.starts[tag],
            session.mesh.neutral,
            session.mesh.action,
            dict(start=tag),
        )
    path = OUT / valid(tag)
    doc = read(path / "neutral.json")
    if (
        doc["inputs"] != session.meta
        or doc["distortion"]
        or checksum(path / "field.npz") != doc["files"]["field.npz"]
    ):
        raise ValueError("Check input provenance")
    cams = {
        k: Lens(
            **{
                attr: np.asarray(v) if attr in ["R", "origin", "size", "center"] else v
                for attr, v in opts.items()
            }
        )
        for k, opts in doc["cameras"].items()
    }
    if set(cams) != set(session.plates):
        raise ValueError("Check lens set")
    with np.load(path / "field.npz") as f:
        field = Field(f["centers"], doc["options"]["sigma"])
        v, u, details = carry(session.mesh, field, f["coeff"])
    return State(
        cams, v, u, dict(source=checksum(path / "neutral.json"), attachments=details)
    )


def read_eyes(session, skull):
    meta = read(IMAGES / "eyesfix1" / "eye.json")
    if meta["source"] != checksum(IMAGES / "skullcheck3" / "pairs.json"):
        raise ValueError("Check pose registration")
    for action in ("neutral", "smile"):
        for code, rec in meta["observations"][action].items():
            k, side = code.split("_")
            if k not in ORDER or rec["status"] != "supported":
                continue
            rgb, warp, sha = plate(skull, k, action)
            if sha != rec["source"]:
                raise ValueError("Check eye photo")
            center = np.asarray(rec["registered"])
            pitch = session.plates[k].plane.pitch
            pl = Plane(center, pitch, (492, 278), 0.105)
            yield action, k, side, pl, Image.fromarray(pl.photo(rgb, warp)), center


def eye(mesh, state, act, k, side, pl, xy):
    c = state.cameras[k]
    v = getattr(state, act)
    screen, globe = inspect(pl, c, mesh, v)
    results = pupil_anchor.compare(
        dict(status="supported", xy=pl.uv(xy)), screen.part, globe, pl.step
    )
    # The unoccluded pupil prediction uses identical anatomical material in
    # every view, independent of visibility or the centroid of the exposed disk.
    ids = np.unique(mesh.tri[mesh.part == 4])
    ids = ids[(mesh.neutral[ids, 0] > 0) == (side == "L")]
    center = c.project(v[ids].mean(0))[:2]
    results.update(
        free_px=float(np.linalg.norm(center - xy)),
        center=center.tolist(),
        uv=pl.uv(center).tolist(),
        bearing=k,
    )
    return clay(screen, pl.step, light=43 if k == "left" else -43), results


def mouth(mesh, labels, state, k, target):
    c = state.cameras[k]
    v = state.action
    coords = c.project(v)
    coords[:, :2] = apply(invert(target.affine), coords[:, :2])
    ids = mesh.part == 5

    def visible(select):
        q = coords.copy()
        q[:, 2] /= 1.0 - c.inverse * q[:, 2]
        t = mesh.tri[select]
        h = raster(q, t, *target.ids.shape[::-1])[0]
        return np.where(h >= 0, labels[select][h], 0)

    results = {}
    for name, hit in (
        ("visible", visible(np.ones(len(ids), bool))),
        ("arch", visible(ids)),
    ):
        available = target.mask
        marked = (target.ids != 0) & available
        item = dict(
            coverage=int(available.sum()),
            marked=int(marked.sum()),
            enamel=float((hit[available] != 0).mean()) if available.any() else None,
            same=(
                float((hit[marked] == target.ids[marked]).mean())
                if marked.any()
                else None
            ),
            conflict=int((target.void & (hit != 0)).sum()),
        )
        results[name] = item
    return results


def draw_eyes(out, table, rows):
    w, h = 306, 173
    sheet = Image.new(
        "RGB", ((w + 5) * (len(table) + 1) + 14, (h + 37) * len(rows) + 59), BG
    )
    g = ImageDraw.Draw(sheet)
    for i, k in enumerate(["Reference", *table]):
        label(g, (9 + i * (w + 5), 14), k, 20, INK, True)
    for j, (act, k, which, tiles) in enumerate(rows):
        for i, (pic, res) in enumerate(tiles):
            x, y = 9 + (w + 5) * i, 48 + j * (h + 37)
            sheet.paste(pic.resize((w, h), Image.Resampling.LANCZOS), (x, y))
            desc = (
                act + " " + k + " " + which
                if not res
                else (
                    f"Visible   {res['error']:.2f} mm"
                    if res["status"] == "visible"
                    else "Hidden"
                )
            )
            label(g, (x, y + h + 4), desc, 16, MINT if i == 0 else INK)
    sheet.save(out, quality=96, subsampling=0)


def run(tag, groups, width=432):
    start = monotonic()
    out = OUT / valid(tag)
    out.mkdir()
    session = load("photo", width)
    mesh = session.mesh
    labels = crown_ids(mesh)
    labels = np.where(mesh.part == 5, labels, 0)
    samples, _, _, proof = read_split()
    skull = read(IMAGES / "skullcheck3/pairs.json")
    allplates = list(read_eyes(session, skull))
    states = {name: package(name, session) for name in groups}
    if len(states) != len(groups):
        raise ValueError("Duplicate comparison")
    obs = {}
    for name, state in states.items():
        rows = {}
        for k in ORDER:
            if proof[k]["image"] != skull["pairs"][k]["tests"]["neutral"]["fixed_sha"]:
                raise ValueError("Different expression photos")
            rows[k] = mouth(mesh, labels, state, k, samples[k])
        obs[name] = dict(mouth=rows, eyes={}, source=state.path)
    tiles = []
    for act, k, side, pl, rgb, center in allplates:
        row = [(rgb, None)]
        for name, state in states.items():
            im, stats = eye(
                mesh,
                state,
                "neutral" if act == "neutral" else "action",
                k,
                side,
                pl,
                center,
            )
            obs[name]["eyes"][act + "_" + k + "_" + side] = stats
            row.append((im, stats))
        tiles.append((act, k, side, row))
    for title in ("neutral", "smile"):
        draw_eyes(out / (title + ".jpg"), states, [t for t in tiles if t[0] == title])
    for name, row in obs.items():
        eyes = [v for k, v in row["eyes"].items() if k.startswith("neutral_")]
        print(
            name,
            "pupils",
            sum(v["status"] == "visible" for v in eyes),
            "free px",
            round(np.median([v["free_px"] for v in eyes]), 2),
            "enamel",
            np.round([v["visible"]["enamel"] for v in row["mouth"].values()], 2),
            flush=True,
        )
    doc = dict(
        inputs=session.meta,
        targets=proof,
        results=obs,
        seconds=round(monotonic() - start, 2),
    )
    write(out / "prediction.json", doc)
    print(tag, doc["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("groups", nargs="+")
    cli.add_argument("--width", type=int, default=432)
    run(**vars(cli.parse_args()))
