"""Fit differential depth on the animation cage. Only left profile is used for fitting."""

from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.ndimage import gaussian_filter, gaussian_filter1d
import sys, json, time
from compare import CACHE, ROOT, profile, align, Y, render, references
from base import unit, normals, ramp, human, config, catmull
from conform import islands, neighbor, LID, mirror
from raster import sample
from PIL import Image, ImageDraw


def field(name):
    with np.load(CACHE / name / "field.npz") as data:
        x, y, z, m = [data[k] for k in ("x", "y", "z", "valid")]
    step = x[0, 1] - x[0, 0]
    return z, m, step, np.array([-x[0, 0], y[0, 0]]) / step


def adapt(v, f, name, mode):
    # v in millimetres. Images use a common 62.5 mm pupil gauge.
    pos = v.copy()
    tag = islands()[2]
    face = np.unique(f[tag == 0])
    x, y, z = pos.T
    normal = normals(pos, f)
    edge = neighbor(len(pos), f)
    eye = np.hypot((abs(x) - 31.25) / 18, y / 8)
    lips = np.hypot(x / 28, (y - v[474, 1]) / 11)
    outer = np.zeros(len(v))
    outer[face] = 1
    front = (
        outer
        * ramp(-53, -8, z)
        * ramp(74, 49, abs(x))
        * ramp(-116, -81, y)
        * ramp(80, 46, y)
    )
    # Anchor the optical and oral interfaces to prevent breaking closures.
    safe = front * ramp(0.68, 1.55, eye) * ramp(0.64, 1.43, lips)
    safe[LID] = safe[mirror()[LID]] = 0
    safe *= ramp(-0.1, 0.42, normal[:, 2])
    if mode in ("slopes", "both"):
        depth, mask, step, c = field(name)
        points = pos[:, :2] * [1 / step, -1 / step] + c

        # Reject the broad depth bias and transfer only local relief.
        def band(width):
            blur = gaussian_filter(mask.astype(float), width / step)
            return gaussian_filter(
                np.where(mask, depth, 0.0), width / step
            ) / np.maximum(blur, 0.01)

        residual = sample(band(0.55) - band(6.0), points)
        A = sparse.eye(len(pos)) - edge
        # Solve the screened graph Laplacian at a similar span.
        low = spsolve((sparse.eye(len(pos)) + 2.6 * A).tocsc(), z)
        target = np.clip(residual - (z - low), -2.2, 2.2)
        reliability = safe * sample(mask.astype("f"), points)
        D = sparse.diags(0.4 + reliability + 12 * (1 - safe) ** 4)
        weight = spsolve((D + 1.6 * A.T @ A).tocsc(), target * reliability)
        pos[:, 2] += weight * safe
    if mode in ("left", "both"):
        # Match support planes row by row after nose translation. Transport
        # broad shifts across nearby loops and retain fine relief separately.
        target = references(name, only_left=True)[0][0]
        for _ in range(2):
            line = profile(pos, f)
            peak = (y < -11) & (y > -52) & (abs(x) < 26)
            nose = -y[np.flatnonzero(peak)[np.argmax(pos[peak, 2])]]
            diff = gaussian_filter1d(np.clip(target - line, -6, 6), 10)
            delta = np.interp(-y - nose, Y, diff)
            amount = (
                front
                * ramp(49, 20, abs(x))
                * ramp(0.75, 1.4, eye)
                * ramp(0.62, 1.55, lips)
            )
            pos[:, 2] += 0.64 * delta * amount
    return pos


def compare(name):
    start = time.monotonic()
    data = np.load(ROOT / ".cache/take84" / name / "body.npz")
    raw = human(config(name))
    mm = data["v"] * 1000
    factor = np.ptp(mm[:, 1]) / np.ptp(raw[:13380, 1] * 100)
    v = (mm - [0, *mm[[6785, 6828], 1:].mean(0)]) / factor
    f = data["f"]
    a, q = catmull(len(v), f)
    t = q[(a @ v)[q, 1].max(1) > -130]
    out = {}
    board = Image.new("RGB", (1200, 782), "#232b33")
    draw = ImageDraw.Draw(board)
    for i, mode in enumerate(("control", "slopes", "left", "both")):
        fitted = adapt(v, f, name, mode)
        smooth = a @ fitted
        line = profile(smooth, t)
        errors = [
            round(float(abs(line - ref).mean()), 3) for ref, _ in references(name)
        ]
        out[mode] = errors
        draw.text(
            (300 * i + 8, 12),
            name + " / " + mode + "   " + str(errors) + " mm",
            fill="#f3cd92",
            font_size=14,
        )
        for k, angles in enumerate([(31, -7, -0.85), (-69, 8, 0.93)]):
            board.paste(render(smooth, t, *angles), (300 * i, 42 + k * 370))
        np.save(CACHE / name / (mode + ".npy"), fitted - v)
    board.save(CACHE / name / "fit.jpg", quality=95)
    out["seconds"] = round(time.monotonic() - start, 2)
    (CACHE / name / "fit.json").write_text(json.dumps(out, indent=2))
    print(name, out, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        compare(name)
