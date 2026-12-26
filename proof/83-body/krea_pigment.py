"""Experimental camera-space hair exclusion and shared skin detail.

The ellipsoid supplies texture coordinates for the scalp only. It is not a
depth observation. Mark projected samples so they can be excluded from a
multi-view shape score. All illumination comes from the independent images.
"""

from functools import lru_cache
import numpy as np
from PIL import Image
import cv2
from scipy.spatial import Delaunay
from krea_camera import project, HOME
from krea_series import pixels, export, smooth, native
from krea_review import digest, bank
from krea_consistency import silhouette
from capture_light import landmarks

W, H = 1280, 1600
# Local exclusions, coordinates in the independent 1280 x 1600 exposures.
# Only hairs outside the eye aperture. Protect the pupil, lid and canthi.
EXCLUDE = {
    "quarter": [
        [
            (225, 813),
            (238, 807),
            (245, 817),
            (244, 838),
            (251, 856),
            (236, 862),
            (221, 845),
        ]
    ],
    "profile": [
        [(227, 800), (237, 800), (256, 818), (261, 831), (244, 833), (226, 826)]
    ],
    "right": [[(1006, 802), (1022, 787), (1044, 782), (1044, 799), (1014, 809)]],
    "lowleft": [
        [
            (433, 531),
            (442, 507),
            (457, 489),
            (483, 483),
            (499, 488),
            (516, 494),
            (486, 496),
            (464, 503),
            (449, 517),
            (441, 539),
        ],
        [
            (222, 687),
            (255, 671),
            (258, 681),
            (248, 697),
            (242, 716),
            (244, 743),
            (239, 754),
            (227, 745),
        ],
    ],
    "lowright": [
        [
            (736, 480),
            (765, 476),
            (794, 474),
            (813, 479),
            (843, 492),
            (839, 509),
            (823, 502),
            (801, 491),
            (780, 487),
            (757, 488),
            (739, 491),
        ],
        [
            (1022, 700),
            (1030, 690),
            (1057, 698),
            (1057, 751),
            (1029, 761),
            (1026, 750),
            (1030, 726),
        ],
    ],
}
EYES = {
    "quarter": [(284, 830, 67, 39), (507, 817, 90, 42)],
    "rightquarter": [(781, 798, 84, 38), (998, 804, 61, 44)],
    "profile": [(263, 835, 32, 28)],
    "right": [(998, 820, 44, 35)],
    "lowleft": [(476, 513, 81, 49), (252, 706, 45, 65)],
    "lowright": [(785, 503, 94, 55), (1019, 716, 48, 61)],
    "front": [(498, 815, 93, 51), (798, 813, 95, 52)],
}


def grid():
    return np.indices((H, W), dtype="f")


def soften(img, sigma):
    return cv2.GaussianBlur(img, (0, 0), sigma)


@lru_cache(maxsize=1)
def anchor():
    src = HOME / "flatview.png"
    if digest(src) != bank.read(src.with_suffix(".review"))["photo"]:
        raise ValueError("Check front")
    with Image.open(src) as orig:
        img = np.asarray(
            orig.convert("RGB")
            .crop(native("front"))
            .resize((W, H), Image.Resampling.LANCZOS)
        )
    points = np.array(landmarks(img))
    if points.shape != (478, 2):
        raise ValueError("Missing front landmarks")
    return img, points


@lru_cache(maxsize=1)
def signal():
    origin, _ = anchor()
    gray = cv2.cvtColor(origin, cv2.COLOR_RGB2GRAY).astype("f")
    band = gray - soften(gray, 10)
    # This forehead and crown patch has no hair, clothing or background.
    patch = band[326:605, 495:782].copy()
    patch -= patch.mean()
    return band, np.clip(patch, -26, 14)


@lru_cache(maxsize=1)
def field():
    """Seamless, seeded sampling of one real crown patch for hidden skin."""
    donor = signal()[1]
    scale = 192
    step = 128
    edge = np.minimum(np.arange(scale), np.arange(scale)[::-1])
    fade = smooth((edge + 0.5) / (scale - step)).astype("f")
    weights = np.outer(fade, fade)
    dest = np.zeros((2048 + scale, 2048 + scale), dtype="f")
    mass = np.zeros_like(dest)
    seed = np.random.default_rng(707)
    for j in range(0, 2048 + 1, step):
        for i in range(0, 2048 + 1, step):
            page = np.rot90(donor, k=int(seed.integers(4)))
            if seed.random() > 0.5:
                page = page[:, ::-1]
            ix, iy = seed.integers(0, np.array(page.shape[::-1]) - scale)
            roi = np.s_[j : j + scale, i : i + scale]
            dest[roi] += page[iy : iy + scale, ix : ix + scale] * weights
            mass[roi] += weights**2
    return (dest / np.sqrt(np.maximum(0.001, mass)))[90:2138, 90:2138].copy()


def scalp(view):
    """Triplanar skin detail on one fixed, approximate cranial envelope."""
    cam, _, _ = project(view, True)
    R = cam.R.astype("f")
    v, u = grid()
    X = (u + 0.5 - W / 2) / 481
    Y = -(v + 0.5 - H / 2) / 481
    center = np.array([0.008, 0.042, -0.067], dtype="f")
    radii = np.array([0.797, 1.193, 1.048], dtype="f")
    origin = X[:, :, None] * R[0] + Y[:, :, None] * R[1] - center
    origin /= radii
    axis = R[2] / radii
    b = np.sum(origin * axis, axis=2)
    a = np.dot(axis, axis)
    disc = b * b - a * (np.sum(origin**2, axis=2) - 1.0)
    depth = (np.sqrt(np.maximum(0, disc)) - b) / a
    position = origin + depth[:, :, None] * axis
    confidence = smooth((disc - 0.03) / 0.16)
    blend = np.abs(position / radii) ** 4
    blend /= np.maximum(0.00001, blend.sum(2, keepdims=True))
    x, y, z = cv2.split((position * radii + center) * 481)
    donor = field()
    out = np.zeros_like(X)
    for i, (col, row) in enumerate(
        [(z + 934, -y + 811), (x + 1205, z + 1254), (x + 765, -y + 1166)]
    ):
        layer = cv2.remap(
            donor, col, row, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
        )
        out += layer * blend[:, :, i]
    out /= np.maximum(0.58, np.sqrt(np.sum(blend * blend, axis=2)))
    return out, confidence


def anatomy(img):
    points = np.asarray(landmarks(img))
    if points.shape != (478, 2):
        return None
    return points


def transfer_skin(img, view):
    """Only high-frequency information on visible feature-free skin."""
    band, _ = signal()
    tex, confidence = scalp(view)
    pts = (
        anatomy(img)
        if view not in ("rear", "profile", "right", "topleft", "topright")
        else None
    )
    use = np.zeros(tex.shape, dtype="f")
    if pts is not None:
        _, reference = anchor()
        # Triangulate once on the reference so points on the hidden half
        # of the face cannot bridge across the visible nose and cheek.
        tri = Delaunay(reference[:468])
        dst = pts[tri.simplices]
        src = reference[tri.simplices]
        ratio = np.linalg.det(dst[:, 1:] - dst[:, :1]) / np.linalg.det(
            src[:, 1:] - src[:, :1]
        )
        fields = np.zeros((H, W, 2), dtype="f")
        for a, b, scale in zip(src, dst, ratio):
            if scale < 0.32 or scale > 2.65:
                continue
            left, top, w, h = cv2.boundingRect(b.astype("f"))
            if not (0 <= left and 0 <= top and left + w < W and top + h < H):
                continue
            m = cv2.getAffineTransform(b.astype("f"), a.astype("f"))
            jac = np.linalg.svd(m[:, :2], compute_uv=False)
            if jac[0] > 2.7 or jac[1] < 0.47:
                continue
            region = np.s_[top : top + h, left : left + w]
            t = np.zeros((h, w), "uint8")
            cv2.fillConvexPoly(t, np.int32(np.rint(b - [left, top])), 1)
            y, x = np.nonzero(t)
            q = np.stack([x + left, y + top, np.ones(len(x))], axis=1) @ m.T
            fields[region][y, x] = q
            use[region][y, x] = 1
        x, y = cv2.split(fields)
        # Exclude mouth, eyes, nostrils, jaw, and the folds they border.
        allow = (
            smooth((y - 848) / 96)
            * smooth((1162 - y) / 108)
            * smooth((abs(x - 651) - 101) / 55)
            * smooth((309 - abs(x - 651)) / 65)
        )
        allow = np.maximum(
            allow, smooth((735 - y) / 82) * smooth((300 - abs(x - 651)) / 100)
        )
        use *= allow
        use = soften(cv2.erode(use, np.ones((9, 9), "uint8")), 6) * use
        direct = cv2.remap(band, fields, None, cv2.INTER_LINEAR)
        tex += use * (np.clip(direct, -25, 19) - tex)
    return tex, confidence, use


def remove_strands(view, img):
    if img.shape != (H, W, 3):
        raise ValueError("Check the native exposure")
    mask = np.zeros((H, W), "uint8")
    for polygon in EXCLUDE.get(view, []):
        cv2.fillPoly(mask, [np.int32(polygon)], 255)
    if mask.any():
        # Thin dark strands, separate from the thicker pigmented lid edge.
        # Filling a whole polygon here can duplicate the dark lid outwards.
        zone = cv2.dilate(mask, np.ones((7, 7), "uint8"))
        patch = cv2.morphologyEx(
            img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        ).astype("f")
        # Limit the support of the closing operator. Only the detected
        # thin dark strokes count as repair in the exported mask.
        amt = soften(np.float32(zone) / 255, 2.1)
        patch = 0.4 * patch + 0.6 * soften(patch, 2.25)
        corrected = np.uint8(
            np.clip(img + (patch - img) * amt[:, :, None] + 0.5, 0, 255)
        )
        if view == "quarter":
            # At the far corner, strand ends in the grey backdrop are
            # wider than a single hair. Continue the silhouette between
            # the two visible boundaries and sample grey on the same row.
            rows, cols = np.mgrid[805:854, 221:257]
            edge = np.interp(
                rows, [805, 813, 824, 837, 849, 854], [236, 239, 243, 250, 252, 252]
            )
            fade = (
                smooth((edge + 3 - cols) / 6)
                * smooth((rows - 805) / 7)
                * smooth((854 - rows) / 9)
            )
            grey = np.median(img[805:854, 210:220], axis=1)[:, None, :]
            patch = corrected[805:854, 221:257]
            patch[:] = np.uint8(patch + (grey - patch) * fade[:, :, None] + 0.5)
        mask = np.uint8(np.max(cv2.absdiff(corrected, img), axis=2) > 1) * 255
        img = corrected
    return img, mask


def clean(view):
    img, mask = remove_strands(view, pixels("detail" + view))
    v, u = grid()
    raw = img.astype("f")
    tex, confidence, use = transfer_skin(img, view)
    # The Wan decoder exaggerates individual dark spots. Reject those
    # positions before projecting a single coherent skin detail estimate.
    skin = smooth((raw[:, :, 0] - raw[:, :, 2] - 8) / 21) * smooth(
        (raw[:, :, 0] - 96) / 47
    )
    skin = cv2.erode(skin, np.ones((13, 13), "uint8"))
    skin *= smooth((raw[:, :, 1] - raw[:, :, 2] + 1) / 12)
    alpha = silhouette(img, 14)
    skin *= cv2.erode(alpha.astype("f"), np.ones((19, 19), "uint8"))
    for x, y, w, h in EYES.get(view, []):
        skin *= smooth((((u - x) / w) ** 2 + ((v - y) / h) ** 2 - 0.86) / 0.73)
    # Preserve the larger structure of the original exposure, with a robust
    # local estimate across dark freckle centres.
    med = cv2.resize(
        cv2.medianBlur(
            cv2.resize(img, (W // 2, H // 2), interpolation=cv2.INTER_AREA), 13
        ),
        (W, H),
        interpolation=cv2.INTER_CUBIC,
    ).astype("f")
    high = raw - med
    limit = 1.0 - 0.91 * smooth((-high[:, :, 1] - 2) / 10)
    neutral = med + high * limit[:, :, None]
    neutral += (
        0.85 * tex[:, :, None] * confidence[:, :, None] * np.float32([0.95, 1.02, 1.08])
    )
    power = soften(skin, 5)
    result = raw + (neutral - raw) * power[:, :, None]
    return (
        np.uint8(np.clip(result + 0.5, 0, 255)),
        np.uint8(255 * power),
        np.uint8(255 * use * power),
        mask,
    )


def preview(view):
    img, atlas, mapped, repair = clean(view)
    for k, out in [
        ("revised", img),
        ("projected", atlas),
        ("borrowed", mapped),
        ("repair", repair),
    ]:
        export(k + view, out)
    print(
        view,
        int((atlas > 30).sum()),
        int((mapped > 30).sum()),
        int((repair > 0).sum()),
        flush=True,
    )
