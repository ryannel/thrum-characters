"""Direct inspection and supplementary cameras. Keep original pixel coordinates."""

import argparse
import numpy as np
from io import BytesIO

from cache100 import exact, REVIEW, folder, write, read, proof, verify, valid
from edit import edit
from character100 import observation, node, scale, stitch
from turn100 import say

FILM = "The same opaque cobalt swimwear has a different finish. It is now made from a single layer of ultra-thin solid matte stretch film, like a flat blue printed transfer. Two seamless full adhesive swim cups fully cover her breasts. The opaque matching swim briefs have full front and full seat coverage. Every edge is flush, without hems, seams, bands, straps or ties. It follows her natural curves with no shaping or compression."


def finish(key, src, seed=12346):
    text = say(
        "Edit the surface finish of the adult model's blue swimsuit in <Picture 1> in place.",
        FILM,
        "Preserve the exact shape and extent of each blue panel. Keep everything else unchanged, down to the pixel. Same adult, face, skin, hands, feet, body contour, stance, camera, scale, framing, colour and light.",
    )
    return edit(key, text, [src], tuple(verify(src)["size"]), seed)


def windows(key):
    from calipers import measure
    from h3_outline import silhouette

    rgb, _, p = measure(key)
    if p.shape != (33, 3):
        raise ValueError(p.shape)
    w, h = verify(key)["size"]
    f = silhouette(rgb)
    y, x = np.where(f)
    xy = p[:, :2] / rgb.shape[1::-1] * (w, h)
    length = np.ptp(y) * h / len(rgb)
    rects = {}

    def add(part, center, fraction):
        side = round(length * fraction / 2) * 2
        tl = np.clip(np.round(center - side * 0.5), 0, (w - side, h - side)).astype(int)
        rects[part] = list(map(int, (*tl, *(tl + side))))

    add("face", xy[0], 0.166)
    for i, side in enumerate(("L", "R")):
        add("hand" + side, 0.32 * xy[15 + i] + 0.68 * xy[19 + i], 0.181)
        add("knee" + side, xy[25 + i], 0.195)
        add(
            "foot" + side,
            0.40 * xy[27 + i] + 0.42 * xy[31 + i] + 0.18 * xy[29 + i],
            0.199,
        )
        add("elbow" + side, xy[13 + i], 0.157)
    meta = dict(
        source=verify(key)["sha"],
        size=[w, h],
        boxes=rects,
        margin=[
            int(x.min()),
            int(y.min()),
            int(rgb.shape[1] - 1 - x.max()),
            int(len(rgb) - 1 - y.max()),
        ],
        angle=[
            round(float(np.degrees(np.arctan2(abs(a), b))), 2)
            for a, b in (xy[15:17] - xy[11:13])
        ],
        min_visibility=round(
            float(p[[11, 12, 13, 14, 15, 16, 25, 26, 27, 28], 2].min()), 3
        ),
    )
    write(folder(key) / "inspection.json", meta)
    return meta


GRID = (
    ("handR", "face", "handL"),
    ("elbowR", "kneeR", "kneeL"),
    ("footR", "elbowL", "footL"),
)


def gallery(key, tag):
    """A check sheet. Images are never upscaled or sharpened."""
    from sheet import board

    meta = windows(key)
    rects = meta["boxes"]
    original = proof(key)
    h = min(576, min(b - y for x, y, r, b in rects.values()))
    image = board(
        [[original.crop(rects[i]) for i in row] for row in GRID],
        GRID,
        "Detail check     /     " + key,
        h,
    )
    mem = BytesIO()
    image.save(mem, "PNG")
    exact(REVIEW / (valid(tag) + ".png"), mem.getvalue())
    print(key, {k: meta[k] for k in ("angle", "margin", "min_visibility")})


def crop_graph(key, selected):
    """Extract native regions on the worker, using the checked camera's boxes."""
    meta = read(folder(key) / "inspection.json")
    if meta["source"] != verify(key)["sha"]:
        raise ValueError("Different capture")
    graph = dict(source=node("LoadImage", image=key + ".png"))
    for name in selected:
        x, y, r, b = meta["boxes"][name]
        graph["raw" + name] = node(
            "ImageCrop", image=["source", 0], x=x, y=y, width=r - x, height=b - y
        )
        graph[name] = scale("raw" + name, 832, 832)
    return graph


def sheet(key):
    panels = ("handR", "handL", "kneeR", "kneeL", "footR", "footL")
    graph = crop_graph(key, panels)
    for i, k in enumerate(("palm", "leg", "toes")):
        graph[k] = stitch(*panels[2 * i : 2 * i + 2])
    graph["top"] = stitch("palm", "leg", "down")
    graph["areas"] = stitch("top", "toes", "down")
    return graph


def closeup(key, source, kind, seed=12345):
    """Only request one anatomical view at a time for joint and digit fidelity."""
    names = {
        "handR": "a close-up of this adult woman's right hand. Show the entire palm, including the wrist, one separate thumb and all four separated fingers. Preserve the lengths, spacing, creases of the palm, folds at the joints and fingertip pads",
        "handL": "a close-up of this adult woman's left hand. Show the entire palm, including the wrist, one separate thumb and all four separated fingers. Preserve the lengths, spacing, creases of the palm, folds at the joints and fingertip pads",
        "kneeR": "a close-up of this adult woman's right knee including the lower thigh, knee and upper shin. Preserve the contour of the kneecap, fine transverse skin folds and tendon",
        "footR": "a close-up of this adult woman's right foot including the ankle, the entire forefoot, all five toes and nails, preserving the toe lengths, little wrinkles and skin texture",
    }
    text = say(
        "Photograph",
        names[kind] + " in <Picture 1>.",
        "Same view, camera orientation, pose, crop, contours and proportions down to the smallest feature. No mirroring. Natural unretouched sharp colour photograph. Keep the same light and background.",
    )
    graph = crop_graph(source, [kind])
    return observation(key, text, graph, ["raw" + kind], [source], (2048, 2048), seed)


def preserve(key, source, kind, seed=12345):
    """Repeat an existing photograph with the feet planted, without labelling left and right."""
    if kind not in ("footR", "footL"):
        raise ValueError(kind)
    text = say(
        "Restore <Picture 1> in higher resolution, as a natural photograph.",
        "Keep both of this adult woman's feet flat on the floor, same scale, camera, exact crop and spacing down to the last pixel. Keep every toe exactly where it is. Copy the partial foot on the edge of the photograph exactly.",
        "Very fine true-to-life sharp skin texture and natural nail detail. Keep the background, colour, lighting and composition unchanged.",
    )
    return observation(
        key,
        text,
        crop_graph(source, [kind]),
        ["raw" + kind],
        [source],
        (2048, 2048),
        seed,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("key")
    cli.add_argument("--finish")
    cli.add_argument("--tag")
    args = cli.parse_args()
    gallery(args.key, args.tag or "check" + args.key)
    if args.finish:
        print(finish(args.finish, args.key))
