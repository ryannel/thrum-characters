"""Coarse, fully covered pose guides for a first latent. Keep photographic renders separate."""

import numpy as np
import cv2
from PIL import Image
from krea_camera import mannequin, project, plan, save, raster, interp, CAMERAS
from krea_portrait import node, read, write, INPUT


def costume(x, y, z):
    """Analytic opaque colour boundary on the pose study's unshaped rig only."""
    lateral = np.abs(x)
    edge = np.interp(
        y, [0.3, 1.3, 3.8, 4.2, 5.25, 5.9], [1.76, 1.75, 1.54, 1.39, 1.09, 0.94]
    )
    back = z < 0.28
    straps = np.where(back, 0.4, 0.68)
    neckline = np.where(back, 5.5, 5.04) + 1.08 * (lateral / straps) ** 2
    leg = -0.63 + 1.02 * np.minimum(lateral, 1.66) ** 0.86
    return (y < np.minimum(neckline, 6.18)) & (y > leg) & (lateral < edge)


def layout(view, width, skin=(210, 171, 153), head=False):
    v, t, n = mannequin()
    cam, q, (x, y, u, b) = project(view, head)
    q[:, :2] = (q[:, :2] - [x, y]) * width / (u - x)
    height = width * (5 if head else 6) // 4
    hit, bar, z = raster(q, t, width, height)
    fg = hit >= 0
    valid = hit[fg]
    coord = interp(v, t, valid, bar[fg])
    normal = interp(n @ cam.R.T, t, valid, bar[fg])
    gate = costume(*coord.T)
    values = np.tile(np.array(skin, "f"), (len(coord), 1))
    values[gate] = [26, 66, 133]
    # A shallow broad gradient, with neither cast shadow nor skin texture.
    rgb = np.full((height, width, 3), 180, dtype="uint8")
    key = np.maximum(0, normal[:, 2]) * 0.17 + 0.855 + normal[:, 1] * 0.03
    rgb[fg] = np.uint8(np.clip(values * key[:, None] + 0.5, 0, 255))
    return Image.fromarray(cv2.GaussianBlur(rgb, (0, 0), width / 1750))


def align(
    prefix,
    view,
    *,
    w=1024,
    head=False,
    other=False,
    amount=0.74,
    setting=0.86,
    edge=512,
):
    ref = "controlfront" if other else "flatview"
    key = "studyproxy" + ("head" if head else "body") + ref + view + str(w)
    path = INPUT / (key + ".png")
    if not path.exists():
        save(
            key,
            layout(
                view, w, skin=(134, 81, 55) if other else (210, 171, 153), head=head
            ),
        )
    shade = (
        "Same entirely bald adult woman, smooth bare skin, green eyes, slight smile."
        if not other
        else "Same adult athlete with brown skin and dark eyes, close cropped hair."
    )
    text = (
        shade
        + " Opaque blue racing swimsuit. Fingers splayed. Soft diffuse light, neutral grey backdrop. Natural photograph."
    )
    base = plan(
        "template" + prefix,
        view,
        head=head,
        w=w,
        ref=ref,
        edge=edge,
        spatial=setting,
        extra=text,
        wan=True,
    )
    g = read(base)
    g["start"] = node("LoadImage", image=path.name)
    g["latent"] = node("VAEEncode", pixels=["start", 0], vae=["vae", 0])
    g["sampler"]["inputs"]["denoise"] = amount
    write(prefix + view, g)
    return prefix + view


def pilot():
    return [
        align(prefix, view, amount=d)
        for view in ("lowleft", "quarter", "profile")
        for prefix, d in [("block", 0.65), ("tint", 0.84)]
    ]


def repeats(prefix, w, d, views=CAMERAS, *, edge=640, setting=0.86):
    """Fixed order. Use full same-character passes separated by the comparison subject."""
    for label, other in (("", False), ("b", True), ("again", False), ("bagain", True)):
        names = []
        for view in views:
            names.append(
                align(
                    prefix + label,
                    view,
                    w=w,
                    amount=d,
                    other=other,
                    edge=edge,
                    setting=setting,
                )
            )
        print(" ".join(names), flush=True)


if __name__ == "__main__":
    print(" ".join(pilot()))
