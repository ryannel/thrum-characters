"""Evaluate three ways of transferring the frontal field, scoring unused 3/4 views."""

from observe import ROOT, CACHE, STEP, OFFSET, screened, coordinates, landmarks
import json, time, sys, cv2
from PIL import Image, ImageDraw
from scipy.interpolate import RBFInterpolator
import numpy as np
from base import unit, ramp, catmull, normals, human, config, triangles
from raster import read, raster, sample, interp


def surface(n):
    data = np.load(ROOT / ".cache/light87" / n / "body.npz")
    ref = data["v"]
    template = human(config(n))[:13380] * 100
    scale = np.ptp(ref[:, 1]) / np.ptp(template[:, 1])
    v = ref / scale
    anchor = template[:, 1].argmin()
    v[:, 1] -= v[anchor, 1] - template[anchor, 1]
    v -= np.r_[0.0, template[[6785, 6828], 1:].mean(0)]
    xyz = (ref - np.r_[0.0, ref[[6785, 6828], 1:].mean(0)]) / scale
    radius = np.hypot((abs(xyz[:, 0]) - 31.25) / 21.0, xyz[:, 1] / 17.0)
    v += (
        np.load(ROOT / ".cache/shape85" / n / "left.npy")
        * ramp(1.05, 1.58, radius)[:, None]
    )
    return v, data["f"], data["uv"], scale


def grid(n):
    v, f, uv, _ = surface(n)
    M, q = catmull(len(v), f)
    pos = M @ v
    norm = normals(pos, q)
    t = triangles(q)
    h, b, z = raster(
        pos * [1 / STEP, -1 / STEP, 1] + [*list(OFFSET / STEP), 0], t, 850, 1130
    )
    normal = np.zeros((*h.shape, 3), "f")
    normal[h >= 0] = unit(interp(norm, t, h[h >= 0], b[h >= 0]))
    return normal, z


def perturb(normal, dz, weight):
    dy, dx = np.gradient(dz, STEP)
    # Derivative of (x,y,z) -> (x,y,z+dz) in the frontal camera.
    offset = np.stack([-dx, dy, dx * 0], axis=2) * normal[:, :, 2:]
    return unit(normal + offset * weight[:, :, None])


def trial(n):
    base, z = grid(n)
    d = np.load(CACHE / n / "relief.npz")
    target = d["normal"]
    mask = d["mask"] * ramp(0.12, 0.57, base[:, :, 2])
    good = (mask > 0.05) & (target[:, :, 2] > 0.25) & (z > -60)
    # Input and camera silhouettes are not identical, even after landmark registration.
    clip = lambda a: a[:, :, :2] * np.float32([-1, 1]) / np.maximum(0.40, a[:, :, 2:])
    delta = np.clip(clip(target) - clip(base), -1.1, 1.1)
    g = screened(delta[:, :, 0], delta[:, :, 1], good, 6.5)
    field = 1.6 * np.tanh(g / 1.6)
    weight = (mask * ramp(0.18, 0.50, target[:, :, 2])).astype("f")
    weight *= ramp(
        0.4, 2.1, cv2.distanceTransform(np.uint8(good), cv2.DIST_L2, 5) * STEP
    )
    proposals = {
        "control": base,
        "height": perturb(base, d["z"], weight),
        "screen": perturb(base, field, weight),
        "direction": unit(base + weight[:, :, None] * 0.72 * (target - base)),
    }
    return proposals, weight, field


def witness(n, side, base):
    folder = CACHE / n
    frame = (
        ROOT
        / ".cache/surface80/sheets"
        / n
        / "137-clean/verified"
        / (side + "-input.json")
    )
    rot = np.asarray(json.loads(frame.read_text())["camera"]["R"])
    p = coordinates(landmarks(ROOT / ".cache/take84" / n), 62.5)[0]
    q = landmarks(folder, side + "-rgb")
    # The control and all variants are compared to identical target samples.
    # This independent 2D landmark warp has no access to the frontal normals.
    ids = np.r_[0:468:3, 468, 473]
    warp = RBFInterpolator(p[ids], q[ids], smoothing=70.0)
    u, v = np.meshgrid(np.linspace(-85, 85, 86), np.linspace(100, -126, 114))
    coarse = warp(np.c_[u.ravel(), v.ravel()]).reshape(*u.shape, 2)
    y, x = np.indices(base.shape[:2], dtype="f")
    uvp = cv2.remap(
        coarse,
        x * STEP / 2,
        y * STEP / 2,
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    rgb = sample(read(folder / (side + "-n.png")), uvp).astype("f")
    observed = unit((rgb - 127.5) * np.float32([-1, 1, 1]))
    support = (
        (observed[:, :, 2] > 0.45)
        & (rgb[:, :, 2] > 155)
        & ((base @ rot.T)[:, :, 2] > 0.46)
    )
    return (observed @ rot).astype("f"), support


def render(v, mask, sign):
    out = np.full(v.shape[:2], 38, "f")
    light = unit(np.array([sign, 0.28, 0.22]))
    out[mask] = np.sqrt(0.125 + 0.84 * np.maximum(0, (v[mask] @ light))) * 244
    return (
        Image.fromarray(out.clip(0, 255).astype("uint8"))
        .crop((105, 137, 745, 937))
        .resize((288, 360), Image.Resampling.LANCZOS)
    )


def compare(n):
    start = time.monotonic()
    fields, weight, field = trial(n)
    base = fields["control"]
    scores = {}
    for side in ("left45", "right45"):
        ref, overlap = witness(n, side, base)
        m = overlap & (weight > 0.68)
        scores[side] = {"count": int(m.sum())}
        for key, p in fields.items():
            angles = np.degrees(np.arccos(np.clip((p[m] * ref[m]).sum(1), -1, 1)))
            scores[side][key] = [
                round(float(a), 3) for a in (np.mean(angles), np.percentile(angles, 95))
            ]
    out = CACHE / n
    selected = fields["direction"]
    np.savez(
        out / "trial.npz",
        weight=weight,
        delta=field,
        control=base,
        screen=fields["screen"],
        direction=selected,
    )
    board = Image.new("RGB", (288 * len(fields), 750), "#223344")
    for i, (k, p) in enumerate(fields.items()):
        ImageDraw.Draw(board).text(
            (i * 288 + 8, 7),
            n + "   " + k + "    " + str(scores["right45"][k][0]) + " deg",
            font_size=14,
        )
        for j, sign in enumerate((-1, 1)):
            board.paste(render(p, base[:, :, 2] > 0.04, sign), (i * 288, 30 + j * 360))
    board.save(out / "direction.jpg", quality=95)
    scores["seconds"] = round(time.monotonic() - start, 2)
    (out / "angles.json").write_text(json.dumps(scores, indent=2))
    print(n, scores, flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        compare(n)
