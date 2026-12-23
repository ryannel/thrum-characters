"""Private study builds. Reads only recipes, fronts, cached landmarks and templates."""

import os

os.environ["THRUM_OFFLINE"] = "1"
import json, shutil, sys, time
import numpy as np
import cv2
from base import (
    ROOT,
    T,
    config,
    obj,
    human,
    skeleton,
    binding,
    attached,
    target,
    ramp,
    triangles,
    normals,
)
from mesh import Mesh, bone_weight
from glb import Document
from conform import islands, neighbor
from clay.anchors import coordinates, frontal, relax_margins
from clay.rig import eye_geometry, GARMENTS, trim_mask
from raster import read, sample, save, raster, interp
from banana import sha
from landmarks import measure
from register import landmarks
from take import animate, face, seated_contact
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

OUT = ROOT / ".cache/take84"
DEV = ("mara", "ivar", "orla", "arun", "ren")
TEST = ("sanaa", "lev")


def pigment(path, img, mesh, origin, center, px):
    size = 2048
    # Flatten broad luminance variation. Side and rear pigment are inferred.
    s = px * 62.5
    cheek = sample(
        img, center + np.array([[-0.54, 0.46], [0.54, 0.46], [0, -0.49]]) * s
    )
    base = np.median(cheek, axis=0)
    small = cv2.resize(img, (384, 384), interpolation=cv2.INTER_AREA).astype("f")
    low = cv2.GaussianBlur(small, (0, 0), max(2.0, s * 384 / img.shape[1] * 0.19))
    tex = np.broadcast_to(base, (size, size, 3)).copy()
    f = triangles(mesh.f)
    uv = mesh.uv * [size, -size] + [0, size]
    hit, b, _ = raster(np.c_[uv, np.zeros(len(uv))], triangles(mesh.ft), size)
    m = hit >= 0
    q = interp(mesh.v, f, hit[m], b[m]) * 100 - origin
    x, y, z = q.T
    uvp = center + q[:, :2] * [px, -px]
    lowval = sample(low, uvp * 384 / np.array(img.shape[1::-1]))
    rgb = sample(img, uvp).astype(float)
    rgb *= (
        np.clip((base.mean() + 1) / (lowval.mean(1, keepdims=True) + 1), 0.70, 1.42)
        ** 0.67
    )
    weight = (
        ramp(-72, -2, z) * ramp(73, 49, abs(x)) * ramp(-115, -63, y) * ramp(103, 46, y)
    )
    # An oral lining must not repeat the lips and beard.
    mouth = islands()[2][hit[m] % len(mesh.f)] == 1
    weight[mouth] = 1
    rgb[mouth] = [79, 31, 32]
    tex[m] = base + (rgb - base) * weight[:, None]
    from scipy.ndimage import distance_transform_edt

    iy, ix = distance_transform_edt(~m, return_distances=False, return_indices=True)
    save(path, tex[iy, ix])


def build(name, *, optics=None, material=None, destination=OUT):
    start = time.monotonic()
    cfg = config(name)
    src = ROOT / "sources" / name
    out = destination / name
    out.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(src / "front.png", out / "front.png")
    if (src / "front.points.json").exists():
        shutil.copyfile(src / "front.points.json", out / "front.points.json")
    measure([out / "front.png"])
    span = cfg.get("pupilSpanMm", 62.5)
    p, center, px = coordinates(landmarks(out), span)
    raw = human(cfg) * 100
    origin = np.r_[0.0, raw[[6785, 6828], 1:].mean(0)]
    body = frontal(raw - origin, p, raw[881, 1] - origin[1], span)
    body, eyes = relax_margins(body, p)
    v = (body + origin) / 100
    joints, w = skeleton(v)
    f, ft, tag = islands()
    uv = obj(T / "base.obj")[1]
    scale = cfg["height"] / np.ptp(v[:13380, 1])
    ground = attached(GARMENTS["Boots"], v)[:, 1].min()
    doc = Document(joints, ground, scale, name)
    doc.g["asset"]["extras"] = dict(
        release=False,
        study="88" if optics else "84",
        inferred=["body", "outfit", "profile", "pigment"],
    )
    shapes = {k: target("faceunits/" + k + ".target")[:13380] for k in face(0)}
    skin = Mesh("Body", v[:13380], f, uv, ft, "Skin", w[:13380], shapes)
    if optics:
        optics.lid_adjust(skin, origin, eyes)
    if material:
        material(doc, out, skin, origin, center, px, p)
    else:
        pigment(out / "skin.png", read(out / "front.png"), skin, origin, center, px)
        doc.material("Skin", [1] * 3, 0.57, dict(base=out / "skin.png"))
    mask = np.logical_or.reduce([trim_mask(path, len(v)) for path in GARMENTS.values()])
    np.savez(
        out / "body.npz",
        v=(skin.v - doc.ground) * scale,
        f=f,
        uv=skin.uv[ft],
        w=skin.w,
        bones=list(joints),
        mask=mask[:13380],
        **{k: d * scale for k, d in skin.shapes.items()},
    )
    visible = skin.take(~mask[f].all(1)).subd()
    doc.mesh(visible, morph_normals=bool(optics))
    for label, path in GARMENTS.items():
        folder = T / path
        _, tex, q, qt, _ = obj(folder / (folder.name + ".obj"))
        i, coeff, *_ = binding(path)
        weights = (w[i] * np.maximum(coeff, 0)[..., None]).sum(1)
        a = neighbor(len(i), q)
        for _ in range(3):
            weights = 0.55 * weights + 0.45 * (a @ weights)
        cloth = Mesh(label, attached(path, v), q, tex, qt, label, weights).subd()
        if label == "Suit":
            seat = seated_contact(doc, cloth)
        if label == "Boots":
            # Stock shoe includes long socks that protrude through the jeans.
            _, group = connected_components(a, directed=False)
            cloth = (
                Mesh(label, attached(path, v), q, tex, qt, label, weights)
                .take(group[q[:, 0]] < 2)
                .subd()
            )
            cloth.w[:] = 0
            for sign, side in [(1, "Left"), (-1, "Right")]:
                cloth.w[sign * cloth.v[:, 0] > 0, list(joints).index(side + "Foot")] = (
                    1.0
                )
            cloth.v[:, 1] += ground - cloth.v[:, 1].min()
        doc.material(
            label,
            [1] * 3,
            0.75,
            {
                k: folder / (folder.name + "_" + s + ".png")
                for k, s in [("base", "diffuse"), ("normal", "normal")]
            },
            double=True,
        )
        doc.mesh(cloth)
    if optics:
        optics.emit(doc, eyes, p, origin, joints, out, center, px)
    else:
        doc.material("Eyes", [1] * 3, 0.24)
        for i, (c, r, ring) in enumerate(eyes):
            eye, t = eye_geometry([(c, r, ring)])
            pupil = p[[468, 473][i]]
            d = np.linalg.norm(eye[:, :2] - pupil, axis=1)
            iris = ramp(6.7, 5.75, d) * ramp(0, 5, eye[:, 2] - c[2])
            pigment_sample = sample(
                read(out / "front.png"),
                center + (pupil + np.array([[4, 0], [-4, 0], [0, -4]])) * [px, -px],
            )
            tone = (np.median(pigment_sample, axis=0) / 255) ** 2.2
            white = (
                np.array([0.58, 0.53, 0.49]) * ramp(16, 3, d)[:, None] * 0.72 + 0.095
            )
            colors = (
                white * (1 - iris[:, None])
                + tone * iris[:, None] * ramp(6.55, 4.7, d)[:, None]
            )
            colors *= 1 - 0.96 * ramp(3.2, 2.1, d)[:, None]
            doc.mesh(
                Mesh(
                    "Globe" + str(i),
                    (eye + origin) / 100,
                    t,
                    np.zeros((len(eye), 2)),
                    t,
                    "Eyes",
                    bone_weight(joints, len(eye)),
                    colors=colors,
                )
            )
    for label, path, color in [
        ("Enamel", "teeth/teeth_base", [0.48, 0.41, 0.32]),
        ("TongueBody", "tongue/tongue01", [0.18, 0.041, 0.039]),
    ]:
        folder = T / path
        _, tex, q, qt, _ = obj(folder / (folder.name + ".obj"))
        a = attached(path, v)
        pivot = v[474] + [0, 0.25, -0.89]
        colors = None
        if label == "Enamel":
            # HM08 teeth_base contains one gum shell followed by 16 lower
            # and 16 upper crowns. Keep each crown rigid in its arch.
            count, groups = connected_components(neighbor(len(a), q), directed=False)
            if count != 33:
                raise ValueError("Unexpected dental topology")
            lower = (groups > 0) & (groups <= 16)
            lower |= (groups == 0) & (a[:, 1] < v[474, 1] + 0.025)
            colors = np.ones_like(a)
            colors[groups == 0] = [0.38, 0.083, 0.086]
            # Register incisal edges to the fitted lip seal, then keep
            # their relative offset through all speech pulses.
            a[~lower, 1] += v[474, 1] - 0.027 - a[groups == 24, 1].min()
            a[lower, 1] += v[474, 1] - 0.018 - a[groups == 4, 1].max()
            a[:, 2] -= 0.012
        else:
            lower = np.ones(len(a), bool)
            a[:, 2] -= 0.11
            a[:, 1] += v[474, 1] - 0.046 - a[:, 1].max()
        delta = np.zeros_like(a)
        delta[lower] = (
            Rotation.from_rotvec([0.31, 0, 0]).apply(a[lower] - pivot)
            + pivot
            - a[lower]
        )
        doc.material(label, color, 0.36)
        doc.mesh(
            Mesh(
                label,
                a,
                q,
                tex,
                qt,
                label,
                bone_weight(joints, len(a)),
                {"jawOpen": delta},
                colors=colors,
            )
        )
    animate(doc, gaze=optics.gaze if optics else None)
    doc.write(out / "take.glb")
    meta = dict(
        subject=name,
        height=cfg["height"],
        seat=seat,
        seconds=round(time.monotonic() - start, 2),
        sha256={
            p.name: sha(p)
            for p in (
                src / "recipe.json",
                out / "front.png",
                out / "front.points.json",
                out / "take.glb",
            )
        },
    )
    (out / "take.json").write_text(json.dumps(meta, indent=2))
    print(name, meta["seconds"], flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name not in DEV + TEST:
            raise ValueError(name)
        build(name)
