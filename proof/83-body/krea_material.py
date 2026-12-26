"""Estimate a diffuse colour reference and a conservative skin sample mask.
Do not use a colour-only derivative to estimate the geometric surface.
"""

from krea_full import HOME, DIM, smooth, Image, cv2, np
from krea_margins import UPPER, LOWER
from krea_register import ANCHOR, EYES, SPAN


def outline(rgb):
    if rgb.shape != (DIM[1], DIM[0], 3):
        raise ValueError(rgb.shape)
    red, green, blue = cv2.split(rgb)
    alpha = (
        (cv2.subtract(red, blue) > 15) | (cv2.subtract(blue, red) > 33) | (green < 82)
    ).astype("uint8")
    # Preserve limb gaps. Fill small interior specular holes only.
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, labels, areas, _ = cv2.connectedComponentsWithStats(alpha)
    alpha = (labels == np.argmax(areas[1:, 4]) + 1).astype("uint8")
    del labels
    _, labels, areas, _ = cv2.connectedComponentsWithStats(1 - alpha)
    alpha[areas[labels, 4] < 30000] = 1
    del labels
    mask = alpha * 255
    return mask


def zones(x, y):
    # Head-specific zones in registered eye coordinates.
    eye = np.zeros(x.shape, dtype="uint8")
    for u, b in zip(UPPER, LOWER):
        outline = np.array(u + b[::-1]) + [300, 550]
        points = (outline - np.array(ANCHOR[:2])) / ANCHOR[2]
        pts = np.rint((points - [x[0, 0], y[0, 0]]) * SPAN * 4).astype("int32")
        cv2.fillPoly(eye, [pts], 255)
    iris = cv2.GaussianBlur(
        cv2.dilate(eye, np.ones((7, 7), np.uint8)), (0, 0), 2.7
    ) / np.float32(255.0)
    nose = smooth((1 - ((x - 0.073) / 0.34) ** 2 - ((y - 0.631) / 0.142) ** 2) / 0.55)
    mouth = smooth((1 - ((x - 0.032) / 0.48) ** 2 - ((y - 1.022) / 0.226) ** 2) / 0.53)
    return iris, nose, mouth


def mean(d, k):
    return cv2.blur(cv2.blur(d, (k, k)), (k, k))


def process(rgb, mask, *, top=None, protected=None):
    """Two outputs. Retain moderate local shape contrast in the camera preview.
    Skin sampling recomputes colour without broad facial or torso brightness.
    """
    top = top or len(rgb)
    camera = np.empty_like(rgb[:top])
    diffuse = np.empty_like(camera)
    valid = np.zeros(camera.shape[:2], dtype="uint8")
    for i in range(0, top, 400):
        a, b = max(0, i - 172), min(i + 400 + 172, len(rgb))
        q = slice(i - a, min(top, i + 400) - a)
        region = np.s_[i : min(i + 400, top)]
        src = rgb[a:b].astype("f")
        alpha = mask[a:b].astype("f") / 255
        blue = smooth((src[:, :, 2] - src[:, :, 0] + 1) / 23)
        body = alpha * (1 - blue)
        use = body.copy()
        head = i < 1700 and protected is None
        offaxis = protected is not None and a < len(protected)
        if head:
            y, x = np.indices(use.shape, dtype="f")
            x = ((x + 0.5) / 4 - 0.5 - EYES[0]) / SPAN
            y = ((y + a + 0.5) / 4 - 0.5 - EYES[1]) / SPAN
            iris, nose, mouth = zones(x, y)
            use *= 1 - np.maximum(np.maximum(iris, mouth), nose)
        if offaxis:
            if protected.shape[1] != rgb.shape[1] or protected.dtype != np.uint8:
                raise ValueError("Check feature protection mask")
            feature = np.zeros_like(alpha)
            sample = protected[a:b]
            feature[: len(sample)] = sample.astype("f") / 255
            use *= 1 - feature
        shrink = use * smooth((src[:, :, 0] - 68) / 70)
        k = 51
        mass = mean(shrink, k)
        med = mean(src * shrink[:, :, None], k) / np.maximum(0.003, mass[:, :, None])
        normal = src - med
        # Isolate pigmentation at shorter wavelengths than the broad illumination.
        # Avoid copying dark crease and exposure boundaries into sampled pigment.
        small = mean(src * shrink[:, :, None], 13) / np.maximum(
            0.003, mean(shrink, 13)[:, :, None]
        )
        high = src - small
        support = smooth((mass - 0.03) / 0.40)
        light = med[:, :, 0] * 0.23 + med[:, :, 1] * 0.70 + med[:, :, 2] * 0.07
        chroma = med[:, :, 0] - med[:, :, 1]
        blush = np.clip(chroma - 37, -10, 14) * 0.54 * support
        colour = np.empty_like(src)
        for channel, key in enumerate([210, 172, 153]):
            colour[:, :, channel] = key + blush * [0.49, -0.40, -0.48][channel]
        detail = np.clip(high, -24, 18) * 0.77 + np.clip(normal, -23, 18) * 0.19
        mat = colour + detail * support[:, :, None]
        # Distinguish a review image from pixels that can contribute to a texture.
        # The iris, nostrils, lips, clothing, border and creases are withheld.
        border = cv2.erode(body, np.ones((17, 17), np.uint8))
        ok = (
            (border > 0.99)
            & (use > 0.997)
            & (support > 0.7)
            & (light > 82)
            & (abs(normal[:, :, 1]) < 38)
        )
        if head:
            ok &= ((abs(x) - 0.5) / 0.318) ** 2 + (y / 0.155) ** 2 > 1
            ok &= ((x - 0.055) / 0.46) ** 2 + ((y - 0.58) / 0.255) ** 2 > 1
            ok &= ((x - 0.035) / 0.52) ** 2 + ((y - 1.03) / 0.26) ** 2 > 1
            ok &= ~((abs(x) > 0.92) & (y > -0.3) & (y < 0.83))
        valid[region] = np.uint8(ok[q]) * 255
        camera_rgb = 0.33 * src + 0.67 * (colour + np.clip(normal, -42, 34) * 0.84)
        if head:
            keep = np.maximum.reduce([iris, mouth * 0.87, nose * 0.65])
            camera_rgb += (src - camera_rgb) * keep[:, :, None]
            mat += (src - mat) * np.maximum.reduce([iris, mouth * 0.85, nose * 0.45])[
                :, :, None
            ]
        if offaxis:
            # Keep the aperture of the eyes, lips and nostrils readable in
            # previews only. No off-axis head pixel goes into the samples.
            camera_rgb += (src - camera_rgb) * feature[:, :, None]
            mat += (src - mat) * feature[:, :, None]
        # Preserve suit coverage. Only the neutralized skin is a texture source.
        neutral = np.array([32, 71, 134], np.float32)
        camera_rgb += (src * 0.45 + neutral * 0.55 - camera_rgb) * blue[:, :, None]
        mat += (neutral + 0.25 * np.clip(high, -12, 12) - mat) * blue[:, :, None]
        feather = cv2.GaussianBlur(alpha, (0, 0), 1.25)
        for out, body_rgb in [(camera, camera_rgb), (diffuse, mat)]:
            out[region] = np.uint8(
                np.clip(180 + (body_rgb[q] - 180) * feather[q, :, None] + 0.5, 0, 255)
            )
    return camera, diffuse, valid


if __name__ == "__main__":
    rgb = np.array(Image.open(HOME / "previewbody.png"))
    mask = outline(rgb)
    for pic, name in zip(
        process(rgb, mask, top=1850), ["tempflat", "tempmat", "tempvalid"]
    ):
        Image.fromarray(pic[:, 2048:3584]).save(HOME / (name + ".png"))
