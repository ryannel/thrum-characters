"""Print a sculptor's ten-view lighting study directly from the selected local field bank."""

from target import SUBJECT, HOME, ORDER, FIT, read_fields, read
import cv2
import numpy as np
from PIL import Image, ImageDraw
from studio import font
from scipy.ndimage import distance_transform_edt


def normalise(n):
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1.0e-6)


def surface(f):
    m = f["mask"]
    N = f["normal"].copy()
    ok = m & (N[:, :, 2] > 0.07)
    near = distance_transform_edt(~ok, return_distances=False, return_indices=True)
    N = normalise(N[tuple(near)])
    # Keep a slim contour at the edge, including unobserved background-adjacent pixels.
    dist = cv2.distanceTransform(m.astype("u1"), cv2.DIST_L2, 5)
    z = f["depth"]
    occlusion = 0
    for px, amount in [(2, 0.43), (6, 0.34), (18, 0.23)]:

        def blur(arr, scale=px):
            return cv2.GaussianBlur(arr.astype("f"), (0, 0), scale)

        mass = blur(f["valid"])
        mean = blur(z * f["valid"]) / np.maximum(0.05, mass)
        occlusion += (
            amount
            * np.clip((mean - z) * 550 / px - 0.08, 0, 1.3)
            * np.clip(mass * 2 - 1, 0, 1)
            * f["valid"]
        )
    ambient = np.exp(-1.5 * occlusion)

    def nl(light):
        return np.maximum(N @ normalise(np.array(light, "f")), 0)

    key = nl([-0.65, 0.80, 0.62])
    bounce = nl([0.96, 0.28, -0.35])
    rim = nl([-0.86, 0.09, -0.52])
    value = (
        0.17
        + 0.12 * N[:, :, 2]
        + 0.06 * N[:, :, 1]
        + 0.65 * key
        + 0.55 * bounce**2
        + 0.32 * rim**2
    ) * ambient
    value = np.clip(0.67 * value + 0.33 * np.round(value * 7) / 7, 0, 1)
    edge = np.clip(0.46 * (dist - 0.2), 0, 1)
    tone = (0.13 + 0.87 * edge) * value
    col = (
        np.array([32, 49, 60])
        + (np.array([247, 236, 215]) - [32, 49, 60]) * tone[:, :, None]
    )
    # The blue overlays are a provenance cue only. Never transfer their colour to mesh.
    c = cv2.GaussianBlur(f["coverage"].astype("f"), (0, 0), 1)[:, :, None]
    col = col * (1 - c) + c * (
        np.array([21, 45, 63]) + np.array([103, 144, 167]) * tone[:, :, None]
    )
    result = np.where(m[:, :, None], col, [239, 238, 233]).astype("u1")
    return Image.fromarray(result)


LABEL = {
    "front": "Front",
    "left45": "Front left",
    "left": "Left",
    "left135": "Back left",
    "rear": "Back",
    "right135": "Back right",
    "right": "Right",
    "right45": "Front right",
    "high": "From above",
    "low": "From below",
}


def print_sheet():
    info = read(HOME / "lock.json")
    out = HOME / "review"
    out.mkdir(exist_ok=True, parents=True)
    W, H = 682, 1023
    gap = 8
    top = 174
    bottom = 92
    bar = 76
    border = 56
    ink = "#1d3440"
    blue = "#25576c"
    page = Image.new(
        "RGB",
        (5 * W + 4 * gap + 2 * border, top + 2 * (H + bar + gap) + bottom),
        "#faf9f5",
    )
    draw = ImageDraw.Draw(page)
    draw.text((border, 32), SUBJECT.title, font=font(64, True), fill=ink)
    draw.text(
        (border, 112),
        f"Body turnaround    ·    {info['height_m']:.2f} m design height    ·    10 source cameras",
        font=font(32),
        fill=blue,
    )
    draw.text(
        (page.width - border, 41),
        "THRUM     /     98",
        anchor="rt",
        font=font(39, True),
        fill=ink,
    )
    draw.text(
        (page.width - border, 116),
        "Surface normals    /    fixed camera light",
        anchor="rt",
        font=font(29),
        fill=blue,
    )
    for i, name in enumerate(ORDER):
        x = border + (i % 5) * (W + gap)
        y = top + (i // 5) * (H + gap + bar)
        s = surface(read_fields(name))
        s.save(out / (name + ".png"))
        page.paste(s, (x, y))
        draw.text((x + 12, y + H + 15), f"{i + 1:02d}", font=font(28), fill=blue)
        draw.text((x + 82, y + H + 11), LABEL[name], font=font(35, True), fill=ink)
        if name not in FIT:
            draw.text(
                (x + W - 8, y + H + 18),
                "CHECK",
                font=font(26, True),
                anchor="rt",
                fill=blue,
            )
    draw.line(
        (
            border,
            page.height - bottom + 8,
            page.width - border,
            page.height - bottom + 8,
        ),
        fill="#a9b5b4",
        width=2,
    )
    draw.text(
        (border, page.height - 58),
        (
            "Whole photograph including swimwear. Checks are excluded from the shape fit."
            if info.get("surface", "").startswith("complete-rgb-person-v")
            else "Blue identifies covered regions. Checks are excluded from the shape fit."
        ),
        font=font(31),
        fill=ink,
    )
    draw.text(
        (page.width - border, page.height - 58),
        "Source set    " + info["fingerprint"][:12],
        font=font(29),
        fill=blue,
        anchor="rt",
    )
    page.save(out / "turnaround.png")
    page.thumbnail((1610, 1400), Image.Resampling.LANCZOS)
    page.save(out / "turnaround.jpg", quality=95, subsampling=0)
    print(out / "turnaround.png")


if __name__ == "__main__":
    print_sheet()
