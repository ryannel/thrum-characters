"""Spend Krea refinement on the subject in each camera, skipping empty backdrop."""

import json
import numpy as np
from PIL import Image
from krea_camera import project, HOME, CAMERAS, verify, digest, plan
from krea_plate import tile
from krea_consistency import silhouette, guide

W, H = 1408, 2112
STRIDE = 32
COLOUR = (
    "Unretouched, sharply focused studio photograph. A cropped detail of an adult athlete with "
    "pale warm skin and a matte opaque blue one-piece racing swimsuit. Fine natural skin texture. "
    "Soft, flat, even, diffuse lighting against a light grey floor and backdrop. True to life."
)


def portrait(view, prefix="cycle", output="detail", strength=0.53, width=1280):
    """Revisit one head at its own camera. Every camera shares the same front."""
    angle = ""
    if view == "rear":
        angle = (
            "The camera sees the back of her bare head and neck. Her face is hidden. "
        )
    elif view.startswith("low"):
        angle = "The camera looks up from below her chin. "
    elif view.startswith("top"):
        angle = "The camera looks down over her bare crown. "
    extra = angle + (
        "Same fully clothed adult woman with smooth hairless skin, bare eyelids, "
        "fine natural freckles and an opaque blue swimsuit. Very soft diffuse light."
    )
    return plan(
        output,
        view,
        head=True,
        w=width,
        edge=640,
        context=prefix + view,
        denoise=strength,
        extra=extra,
        wan=True,
    )


def transfer(view, prefix="cycleb", output="transfer", strength=0.72, width=768):
    hint = "Back of head. " if view == "rear" else ""
    hint += (
        "The same middle-aged adult woman with brown skin and very short black hair, "
        "fully dressed in an opaque blue swimsuit. Soft, even studio lighting."
    )
    return plan(
        output,
        view,
        head=True,
        w=width,
        edge=640,
        context=prefix + view,
        ref="controlfront",
        denoise=strength,
        extra=hint,
        wan=True,
    )


def face_box(view):
    a, b, u, v = np.float64(project(view, True)[2]) / 4
    v -= min(b, 0)
    return (a, max(0.0, b), u, v)


def best_cover(mask):
    """Choose overlapping windows on the 1408 grid by a greedy set cover.

    A window earns credit only for occupied 32 px cells inside its inset.
    Any remaining edge pixels are reported from the exact per-pixel check.
    """
    if mask.shape != (H, W) or mask.dtype != bool:
        raise ValueError("Check body mask")
    cell = mask.reshape(H // STRIDE, STRIDE, W // STRIDE, STRIDE).mean((1, 3))
    y, x = np.where(cell > 0)
    nodes = cell[y, x]
    sizes = [
        (384, 384),
        (320, 448),
        (448, 320),
        (384, 448),
        (448, 384),
        (448, 448),
        (288, 544),
        (544, 288),
        (352, 512),
        (512, 352),
        (256, 448),
        (448, 256),
        (288, 320),
        (320, 288),
    ]
    candidates = []
    costs = []
    for w, h in sizes:
        # Keep a 32-pixel overlap at both boundaries on every interior window.
        for iy in range(0, H - h + 1, STRIDE):
            for ix in range(0, W - w + 1, STRIDE):
                candidates.append([ix, iy, ix + w, iy + h])
                costs.append(3 + 14 * ((w * h) / (384 * 384)) ** 1.35)
    cand = np.int32(candidates)
    x = x.astype(np.int32) * STRIDE
    y = y.astype(np.int32) * STRIDE
    left, top, right, bottom = cand[:, :, None].transpose(1, 0, 2)
    present = (
        (x >= left + STRIDE)
        & (y >= top + STRIDE)
        & (x <= right - 2 * STRIDE)
        & (y <= bottom - 2 * STRIDE)
    )
    useful = present.any(1)
    present = present[useful]
    cand = cand[useful]
    costs = np.float32(costs)[useful]
    if not len(nodes):
        raise ValueError("Empty region")
    # Sparse candidate matrix with deterministic, cost-aware tie breaking.
    from scipy.sparse import csr_matrix

    active = csr_matrix(present, dtype="f")
    importance = np.float32(0.65 + 0.35 * nodes)
    ids = []
    need = present.any(0)
    while np.any(need):
        scores = (active @ (importance * need)) / costs
        k = int(np.argmax(scores))
        if scores[k] <= 0:
            raise RuntimeError("No useful window")
        ids.append(k)
        need &= ~present[k]
    # Remove redundant windows, then shrink each to its indispensable cells.
    for idx in ids[::-1]:
        if np.all(present[[k for k in ids if k != idx]].any(0)[present[idx]]):
            ids.remove(idx)
    coverage = present[ids].sum(0)
    for i, idx in enumerate(ids):
        core = present[idx] & (coverage == 1)
        options = np.where(present[:, core].all(1))[0]
        if len(options):
            price = costs[options]
            alt = options[np.argmin(price - 0.002 * present[options].sum(1))]
            coverage = coverage - present[idx] + present[alt]
            ids[i] = alt
    boxes = [tuple(map(int, cand[k])) for k in ids]
    covered = np.zeros_like(mask)
    for x, y, u, v in boxes:
        covered[y + 12 : v - 12, x + 12 : u - 12] = True
    return boxes, dict(
        pixels=int(mask.sum()),
        missed=int((mask & ~covered).sum()),
        seconds=round(float(costs[ids].sum()), 1),
    )


def support(name, view, dry=False):
    if dry:
        mask = guide(name)
    else:
        verify(name)
        mask = silhouette(Image.open(HOME / (name + ".png")).convert("RGB"))
    if mask.shape != (H, W):
        raise ValueError(name)
    # Photo pixels in the portrait window will get a separate native pass.
    x, y, a, b = map(round, face_box(view))
    mask[y + 19 : b - 32, x + 24 : a - 24] = False
    return mask


def prepare(view, *, prefix="cycle", dry=False):
    name = prefix + view
    mask = support(name, view, dry)
    boxes, row = best_cover(mask)
    if not dry:
        dest = HOME / "windows"
        dest.mkdir(exist_ok=True)
        jobs = []
        for i, box in enumerate(boxes):
            label = f"part{view}{i:02}"
            tile(label, name, box, 4, 0.245, COLOUR, steps=5)
            jobs.append(label)
        record = dict(
            photo=digest(HOME / (name + ".png")),
            jobs=dict(zip(jobs, boxes)),
            coverage=row,
        )
        path = dest / (name + ".json")
        if path.exists() and json.loads(path.read_text()) != json.loads(
            json.dumps(record)
        ):
            raise ValueError("Different plan for " + name)
        path.write_text(json.dumps(record, indent=2))
        return jobs
    return len(boxes), row


if __name__ == "__main__":
    for view in CAMERAS[1:]:
        print(view, *prepare(view, dry=True), flush=True)
