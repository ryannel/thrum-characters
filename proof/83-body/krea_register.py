"""Camera registration for the Krea face and body. Never sends a request."""

from PIL import Image
import numpy as np
import cv2
from krea_face import smooth, blur
from krea_portrait import INPUT, HOME
from krea_review import verify

# Coordinates in 1408 x 2112 full-frame space. Face pitch stays native to the portrait.
EYES = (705.2, 218.15)
SPAN = 76.44
ANCHOR = (512, 604, 242.57)
ROI = (512, 16, 896, 464)


def corners(source, zoom=4):
    if source.startswith("study"):
        path = INPUT / (source + ".png")
    else:
        verify(source)
        path = HOME / (source + ".png")
    photo = np.asarray(Image.open(path).convert("RGB"))
    box = ROI
    a, b, c, d = box
    w, h = (c - a) * zoom, (d - b) * zoom
    y, x = np.indices((h, w), dtype="f")
    x = (x + 0.5) / zoom + a - 0.5
    y = (y + 0.5) / zoom + b - 0.5
    rx = (x - EYES[0]) * ANCHOR[2] / SPAN + ANCHOR[0]
    ry = (y - EYES[1]) * ANCHOR[2] / SPAN + ANCHOR[1]
    factor = photo.shape[1] / 1024.0
    head = cv2.remap(
        photo,
        (rx + 0.5) * factor - 0.5,
        (ry + 0.5) * factor - 0.5,
        cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype("f")
    return x, y, head


def guide(source, zoom=4):
    verify("rigfull")
    x, y, head = corners(source, zoom)
    a, b, c, d = ROI
    body = np.asarray(
        Image.open(HOME / "rigfull.png")
        .crop(ROI)
        .resize((x.shape[1], x.shape[0]), Image.Resampling.LANCZOS)
    ).astype("f")
    # Reference plate uses neutral grey. Preserve individual ears and crown, then
    # continue onto the measured neck boundary. No original hair enters here.
    red = head[:, :, 0] - head[:, :, 2]
    matte = smooth((red - 4) / 18)
    edge = blur(matte, zoom * 0.35)
    edge = smooth((edge - 0.1) / 0.8)
    body_edge = smooth((body[:, :, 0] - body[:, :, 2] - 4) / 22)
    center = 705.0
    # Do not let the chroma key remove iris, sclera or nostril pixels.
    edge = np.maximum(
        edge, smooth((1.0 - ((x - center) / 80) ** 2 - ((y - 209) / 126) ** 2) / 0.07)
    )
    neck = smooth((y - 296) / 11)
    width = np.interp(
        y,
        [287, 295, 301, 307, 314, 322, 334, 346, 357, 365, 376, 392],
        [69, 65, 61, 58.8, 58, 57.4, 57, 56.9, 57.6, 58.7, 64, 80],
    )
    contour = smooth((width + 0.9 - abs(x - center)) / 1.85)
    blend = smooth((y - 355) / 18)
    body_edge = contour * (1.0 - blend) + body_edge * blend
    skin = edge * (1 - neck) + body_edge * neck
    # Reconstruct the strip of backdrop uncovered by the new silhouette.
    sides = (
        body[:, : zoom * 32].mean(1)[:, None, :]
        + body[:, -zoom * 32 :].mean(1)[:, None, :]
    ) * 0.5
    bg = blur(sides, 4 * zoom).reshape(-1, 1, 3)
    w = smooth((y - 361) / 29)
    w = np.maximum(w, smooth((abs(x - center) - 113) / 23))
    backdrop = bg + (body - bg) * w[:, :, None]
    # The observed throat in the main image was in dark cast shadow. Fill from the
    # registered throat only up to the collar before generating the junction.
    throat = smooth((y - 346) / 40)
    bridge = body.copy()
    cast = (1 - smooth((y - 363) / 48)) * smooth((y - 299) / 16)
    bridge += (np.array([201, 164, 146]) - blur(body, 1.4 * zoom)) * cast[:, :, None]
    bridge = np.clip(bridge, 0, 255)
    use = np.maximum(
        throat, smooth((y - 295) / 18) * smooth((abs(x - center) - 42) / 14)
    )
    colour = head + (bridge - head) * use[:, :, None]
    mixed = backdrop + skin[:, :, None] * (colour - backdrop)
    mix = smooth((y - 391) / 21) * 1.0
    mixed += mix[:, :, None] * (body - mixed)
    return np.uint8(np.clip(mixed + 0.5, 0, 255)), skin, body


def save(source):
    pic, skin, _ = guide(source)
    Image.fromarray(pic).save(INPUT / ("studyjoin" + source + ".png"))


if __name__ == "__main__":
    save("studybald")
