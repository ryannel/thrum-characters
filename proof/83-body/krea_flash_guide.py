"""Camera priors for the unconditioned flash portrait, never finished exposures.

The silhouette uses the earlier 606 proxy. Preserve the diffuse face of
the new generation. Keep the eyebrows and dark eyelid margins out of the
conditioning signal. Do not copy projected texture onto the reverse scalp.
"""

from functools import lru_cache
import sys
import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from krea_seed_guide import render, sample, smooth, BASE, filename
from krea_seed_review import get, reception
from krea_switch import ROOT as PREV, INPUT as INPUT_OLD
from krea_review import digest, bank
from krea_camera import CAMERAS
from krea_latent_run import ROOT

PHOTO = "4125dd939365881c854a095c5ff511f905db40757e891816b86b053b818d1c84"
CENTER = (387.08, 418.12)
SCALE = 194.27 / 0.615
INPUT = ROOT / "inputs"
OPENINGS = (
    (
        [247, 254, 265, 277, 290, 300, 311, 320, 329, 334],
        [424.5, 421.5, 415, 409.5, 408, 408, 412, 417, 424, 428],
        [425, 428.5, 432, 435, 435.5, 434.5, 433, 431, 430, 428],
    ),
    (
        [437, 443, 454, 465, 476, 488, 498, 509, 519, 526],
        [428, 424, 416, 410, 406, 405, 407, 412, 418, 423],
        [428, 429.5, 430, 431, 432, 433, 432.5, 430, 427, 423],
    ),
)
VIEWS = ("front", "lowright", "quarter", "lowleft")


@lru_cache(maxsize=3)
def plane(amount):
    if amount not in (0.50, 0.82, 1.0):
        raise ValueError("Check illumination")
    n = "purecolour"
    path = get(n)
    trial = bank.read(PREV / "focus.json")[n]
    if (
        digest(path) != PHOTO
        or trial["inputs"]
        or reception(n, trial)["photo"] != PHOTO
    ):
        raise ValueError("Re-register any other face")
    with Image.open(path) as im:
        original = np.array(im.convert("RGB"), np.float32)
    y, x = np.indices(original.shape[:2], dtype="f")
    if original.shape != (960, 768, 3):
        raise ValueError("Portrait size")
    # Keep the low-saturation halftones instead of replacing all skin with
    # a single flat colour. The remaining sheen is measured on the output.
    raw = original.copy()
    coverage = np.ones_like(y)
    opening = 0.0 * x
    for xx, top, bot in OPENINGS:
        r = np.clip(x, xx[0], xx[-1])
        hi = PchipInterpolator(xx, top)(r).astype("f")
        lo = PchipInterpolator(xx, bot)(r).astype("f")
        side = np.maximum(xx[0] - x, x - xx[-1])
        edge = np.maximum(hi - y, y - lo)
        aperture = smooth((0.55 - edge) / 1.7) * smooth((0.5 - side) / 3.0)
        arc = (
            np.sin(np.clip((r - xx[0]) / (xx[-1] - xx[0]), 0, 1) * np.pi).clip(0, 1)
            ** 0.7
        )
        # The inside of the opening is sampled. The narrow transition,
        # upper-lid crease and line outside each aperture are analytic.
        upper = np.exp(-0.5 * ((hi - 10 * arc - 4 - y) / 1.75) ** 2) * arc
        lower = np.exp(-0.5 * ((lo + 8 * arc + 2 - y) / 2.6) ** 2) * arc
        ridge = np.exp(-0.5 * ((edge - 1.6) / 1.6) ** 2)
        crease = np.exp(-0.5 * ((hi - 8 - y) / 23) ** 2)
        colour = BASE + np.float32([-15, -22, -22]) * crease[:, :, None]
        colour -= (
            np.float32([17, 22, 22]) * (upper + 0.38 * lower + 0.56 * ridge)[:, :, None]
        )
        mix = smooth((23 - side) / 20) * smooth((30 - edge) / 16)
        raw += (colour - raw) * mix[:, :, None]
        raw += (original - raw) * aperture[:, :, None]
        coverage += (aperture - coverage) * mix
        opening = np.maximum(opening, aperture)
        # Exclude pigment of the brow. Do not cut into the eye corners.
        brow = (
            smooth((82 - side) / 32) * smooth((y - 273) / 58) * smooth((409 - y) / 23)
        )
        brow *= 1 - smooth((15 - edge) / 12)
        brow = np.maximum(
            brow,
            smooth((54 - side) / 29)
            * smooth((y - 328) / 24)
            * smooth((428 - y) / 33)
            * smooth((side + 7) / 22),
        )
        val = (
            np.float32([211, 172, 154])
            + np.float32([-8, -11, -10]) * smooth((y - 329) / 68)[:, :, None]
        )
        raw += (val - raw) * brow[:, :, None]
        coverage *= 1 - brow

    def core(a, b, c, d):
        return smooth((1 - ((x - a) / c) ** 2 - ((y - b) / d) ** 2) / 0.5)

    lips = core(387, 615, 114, 57)
    nose = core(387, 526, 61, 44)
    broad = cv2.GaussianBlur(raw, (0, 0), 17)
    # Symmetric ring flash still has contrast between bridge, lips and
    # cheek. Preserve local contrast with calibrated intensity reduction.
    strength = 1.0 - (1.0 - amount) * (1 - np.maximum.reduce((opening, lips, nose)))
    skin = BASE + strength[:, :, None] * (broad - BASE) + 0.94 * (raw - broad)
    edge_top = np.interp(
        x,
        [130, 190, 228, 264, 300, 355, 422, 477, 503, 527, 572, 639],
        [464, 364, 297, 239, 216, 197, 221, 238, 270, 321, 389, 490],
    )
    anatomy = (
        core(387, 441, 216, 294)
        * smooth((y - edge_top) / 57.0)
        * smooth((173 - abs(x - 383)) / 44.0)
    )
    anatomy = np.maximum(anatomy, core(381, 596, 131, 95))
    # Remove the remaining hotspot at the top central forehead and at
    # the tip of the nose while leaving the openings unchanged.
    hot = core(381, 281, 165, 94)
    sheen = core(383, 518, 37, 29)
    diff = np.clip(broad[:, :, 1] - 172, 0, 48) * (hot + 0.62 * sheen)
    skin -= diff[:, :, None]
    return np.float32(np.clip(skin, 0, 255)), coverage * anatomy, opening, anatomy


@lru_cache(maxsize=2)
def bare_plane(amount):
    """A second independent starting method, from the bald text trajectory."""
    from krea_latent_run import check

    clean = amount == 0.61
    n = "lid63b" if clean else "clinic4"
    r = check()[n]
    pin = "8cf76b5a2342d47e905a4e95fbeecbd268975c2494b1cbe9a9cbef3f5b5b3695"
    if clean:
        pin = "cafb1749768587bb758a977fec3d6c14dfbe5e38e20ca73580ea5db15f64ceef"
    if (
        r["inputs"]
        or reception(n, r, directory=ROOT)["photo"] != pin
        or amount not in (0.34, 0.67, 0.61)
    ):
        raise ValueError("Check raw bald exposure")
    with Image.open(ROOT / (n + ".png")) as photo:
        image = np.array(photo.convert("RGB"), np.float32)
    y, x = np.indices(image.shape[:2], dtype="f")

    def area(a, b, c, d):
        return smooth((1.0 - ((x - a) / c) ** 2 - ((y - b) / d) ** 2) / 0.56)

    eyes = area(284, 355, 58, 24) + area(476, 354, 58, 24)
    nose = area(380, 475, 57, 20)
    mouth = area(380, 552, 99, 44)
    # Keep anatomically dark features. Reduce broad skin luminance
    # variation before it can become a baked shadow on the rotated guide.
    strength = amount + (1 - amount) * np.maximum.reduce([eyes, mouth, nose])
    middle = cv2.GaussianBlur(image, (0, 0), 8)
    broad = cv2.GaussianBlur(image, (0, 0), 28)
    tone = (
        BASE
        + strength[:, :, None] * (broad - BASE)
        + (0.47 + 0.53 * strength[:, :, None]) * (middle - broad)
        + image
        - middle
    )
    # No jewellery, background, under-jaw cast shadow or ears in this layer.
    frame = area(379.5, 364, 213, 322) * smooth((196 - abs(x - 379.5)) / 37)
    frame = np.maximum(frame, area(379, 541, 137, 104))
    return np.float32(np.clip(tone, 0, 255)), frame, eyes, frame


def field(v, xyz, normals, amount=0.82):
    x, y, z = xyz.T
    # No tiling at all. The reverse side contains no frontal pixels.
    if v in ("rear", "topleft", "topright"):
        return np.tile(BASE, (len(x), 1)), np.zeros_like(x)
    if amount == 0.73:
        # Both inputs start from text. Preserve 707's mouth, dimples, cheek
        # and eye colour. Use the clean 606 for the upper lids and bare scalp.
        original, w = field(v, xyz, normals, 0.71)
        clear, u = field(v, xyz, normals, 0.61)
        lower = smooth((7.188 - y) / 0.102) * smooth((y - 6.15) / 0.22)
        lower *= smooth((0.63 - abs(x)) / 0.17) * smooth((z - 0.83) / 0.30)
        eye = ((abs(x) - 0.306) / 0.065) ** 2 + ((y - 7.284) / 0.035) ** 2
        iris = smooth((1.28 - eye) / 0.75) * smooth((z - 0.90) / 0.23)
        share = np.maximum(lower, 0.83 * iris)
        return clear + (original - clear) * share[:, None], u + (w - u) * share
    if amount == 0.71:
        from krea_copper import registered, coordinates

        photo, weight, opening, anatomy = registered()
        u, t = coordinates(x, y)
    elif amount in (0.34, 0.67, 0.61):
        photo, weight, opening, anatomy = bare_plane(amount)
        u = 379.94 + x * 191.47 / 0.615
        t = 354.65 + (7.284 - y) * 191.47 / 0.615
        if amount == 0.61:
            dx = x * 189.28 / 0.615
            dy = (7.284 - y) * 189.28 / 0.615
            # The raw lid test opens the eye wider than the target. A narrower
            # aperture is a choice on the guide, never on a sampled photograph.
            site = smooth((71 - abs(abs(dx) - 94.64)) / 22) * smooth(
                (54 - abs(dy)) / 32
            )
            u = 380.99 + dx + 0.007 * dy
            t = 355.1 + dy * (1.0 + 0.14 * site) - 0.007 * dx
    else:
        photo, weight, opening, anatomy = plane(amount)
        h = x * SCALE
        k = (7.284 - y) * SCALE
        u = CENTER[0] + h + 0.012 * k
        t = CENTER[1] + k - 0.012 * h
    pos = sample(photo, u, t)
    confidence = sample(weight, u, t)
    iris = sample(opening, u, t)
    core = sample(anatomy, u, t)
    near = (
        smooth((z - 0.79) / 0.30)
        * smooth((0.68 - np.abs(x)) / 0.15)
        * smooth((y - 6.12) / 0.12)
    )
    near *= np.maximum(smooth((normals[:, 2] + 0.32) / 0.72), iris)
    lips = (
        smooth((0.37 - abs(x)) / 0.09)
        * smooth((0.11 - abs(y - 6.65)) / 0.04)
        * smooth((z - 1.1) / 0.21)
    )
    front = np.maximum(near, lips)
    return BASE + (pos - BASE) * (front * core)[:, None], front * confidence


def edit(v, xyz, normals):
    """Reduce latent noise in the eye and brow regions on their actual rays."""
    x, y, z = xyz.T
    if v in ("rear", "topleft", "topright"):
        return np.ones(len(x), "f")
    reach = ((abs(x) - 0.305) / 0.294) ** 2 + ((y - 7.35) / 0.241) ** 2
    protect = smooth((1.50 - reach) / 0.93) * smooth((z - 0.84) / 0.29)
    return np.clip(1.0 - 0.94 * protect, 0, 1)


def key(v, role, amount=0.82):
    if v not in CAMERAS or role not in ("start", "projected", "guide", "edit"):
        raise ValueError(v)
    return "studytrajectoryc" + str(int(100 * amount)) + v + role + ".png"


@lru_cache(maxsize=1)
def spectrum():
    """Non-periodic, deterministic guide grain. No photograph used in this field."""
    rng = np.random.default_rng(606)
    layers = []
    for _ in range(3):
        bands = []
        for sigma in (0.65, 2.8, 11.0, 43.0):
            grain = rng.standard_normal((1536, 1536), dtype="f")
            smoothed = cv2.GaussianBlur(grain, (0, 0), sigma)
            bands.append((smoothed - smoothed.mean()) / smoothed.std())
        layers.append(np.stack(bands, -1))
    return layers


def surround(points, normals, values, influence, *, broad=False):
    """Carry continuous variation onto the smooth regions of the pose input."""
    p = (points - [0.0, 6.8, 0.55]) * 360
    # Three projections at different angles avoid UV seams and a repeating patch.
    x, y, z = p.T
    weights = normals**4
    weights /= np.maximum(np.linalg.norm(weights, axis=1, keepdims=True), 1e-8)
    field = sum(
        w[:, None] * sample(layer, 768 + u, 768 + v)
        for layer, (u, v), w in zip(spectrum(), [(y, z), (z, x), (x, y)], weights.T)
    )
    fine, middle, broken, wide = field.T
    if broad:
        # A soft colour change to cue the curved scalp. No points or dots.
        chroma = np.float32([1.3, 0.45, 0.57]) * broken[:, None]
        offset = (
            np.float32([3.0, 0.0, 4.0])
            + chroma
            + (wide * 1.35 + middle * 0.45)[:, None]
        )
        return values + offset * (1.0 - np.clip(influence[:, None], 0, 1))
    warm = np.clip(broken + 0.35 * wide, -2.2, 2.2)
    intensity = 3.2 * fine + 1.55 * middle + 1.15 * broken + 0.65 * wide
    # Sparse spots are all guide, never measured pigmentation.
    intensity -= 15.0 * smooth((middle + 0.4 * fine + 0.32 * broken - 2.55) / 1.15)
    tint = np.float32([1.5, -0.35, 0.8]) * warm[:, None]
    offset = np.float32([2.0, -1.0, 4.0]) + tint + intensity[:, None]
    return values + offset * (1.0 - np.clip(influence[:, None], 0, 1))


def veil(v, xyz, normals, *, nose_strength=0.64):
    baseline = edit(v, xyz, normals)
    if v in ("rear", "topleft", "topright"):
        return baseline
    x, y, z = xyz.T
    nose = (x / 0.207) ** 2 + ((y - 6.94) / 0.163) ** 2
    lips = (x / 0.388) ** 2 + ((y - 6.64) / 0.146) ** 2
    guard = np.maximum(
        nose_strength * smooth((1.45 - nose) / 0.94),
        0.89 * smooth((1.47 - lips) / 0.93),
    )
    return np.minimum(baseline, 1.0 - guard * smooth((z - 0.95) / 0.24))


def broad_tone(points, normals, values, influence):
    return surround(points, normals, values, influence, broad=True)


def partial_nose(v, xyz, normals):
    return veil(v, xyz, normals, nose_strength=0.26)


def make(v, amount=0.82):
    INPUT.mkdir(exist_ok=True, parents=True)
    grain = amount == 0.61
    # Matched high-denoise turn uses the clean lid guide without the
    # synthetic grain, whose fine points were amplified in the pilots.
    field_amount = (
        0.61 if amount in (0.62, 0.63, 0.64) else 0.71 if amount == 0.72 else amount
    )
    data = render(
        v,
        True,
        colour=lambda view, xyz, normals: field(view, xyz, normals, field_amount),
        occlusion=veil
        if amount in (0.64, 0.71)
        else partial_nose
        if amount in (0.72, 0.73)
        else edit,
        surround=surround
        if grain
        else broad_tone
        if amount in (0.63, 0.64, 0.71, 0.72, 0.73)
        else None,
    )
    for role, arr in data.items():
        name = key(v, role, amount)
        p = INPUT / name
        if not p.exists():
            Image.fromarray(arr).save(p)
        with Image.open(p) as old:
            if not np.array_equal(np.array(old), arr):
                raise ValueError("Changed " + name)
        if role == "guide" and digest(p) != digest(
            INPUT_OLD / filename(v, True, "fit", "guide")
        ):
            raise ValueError("Changed camera " + name)
    print(v, amount, int(np.count_nonzero(data["projected"])), flush=True)


if __name__ == "__main__":
    for amount in (0.82, 0.5):
        for v in sys.argv[1:] or VIEWS:
            make(v, amount)
