"""Local focus controls. Retain the global camera, measure edge drift, never backfill lost digits."""

from PIL import Image
import numpy as np
import cv2
from krea_camera import HOME, CAMERAS, source, project, mannequin, read, verify
from krea_plate import tile
from krea_series import OUT, bank, pixels
from krea_full import tile_residual
from krea_consistency import silhouette, overlap


def limbs(v):
    xyz, _, _ = mannequin()
    _, tri, _, _, parts = source()
    cam, q, _ = project(v, False)
    points = q * 0.25

    def box(region):
        x, y = np.mean([region[:, :2].max(0), region[:, :2].min(0)], axis=0)
        extent = np.ptp(region[:, :2], axis=0).max()
        side = int(np.ceil(max(288, extent + 90) / 32)) * 32
        a = int(np.clip(np.round((x - side / 2) / 8) * 8, 0, 1408 - side))
        b = int(np.clip(np.round((y - side / 2 - 26) / 8) * 8, 0, 2112 - side))
        return (a, b, a + side, b + side), float(np.mean(region[:, 2]))

    hands = [box(points[tri[parts[k]]].reshape(-1, 3)) for k in ("Left", "Right")]
    feet = [box(points[(xyz[:, 0] * s > 0) & (xyz[:, 1] < -6.92)]) for s in (-1, 1)]
    data = {}
    for title, items in (("hand", hands), ("foot", feet)):
        # In strict profile the two limbs superimpose. Use one window.
        for i, (rect, z) in enumerate(sorted(set(items), key=lambda q: -q[1])):
            if i and v in ("profile", "right"):
                continue
            data[title + str(i)] = rect
    return data


def prepare(v, part, amount, prefix):
    rect = limbs(v)[part]
    hand = part.startswith("hand")
    cue = (
        "A close-up of a single human hand and wrist seen obliquely. Relaxed, gently splayed fingers, "
        "one thumb, short natural nails, tendons and soft knuckle creases."
        if hand
        else "A close-up of one bare adult foot and ankle. Naturally rounded toes and short toenails."
    )
    cue += " Very sharp unretouched photograph of an adult athlete with clear pale skin. Light grey background, even soft light. Everything in focus."
    name = prefix + v + part
    tile(name, "cycle" + v, rect, 4, amount, cue, steps=6)
    return name


def pilot():
    # Selected for a blurred near hand, foreshortening and a partially visible ankle.
    return [
        prepare("quarter", part, d, k)
        for part in ("hand0", "hand1", "foot0")
        for k, d in [("focusm", 0.39), ("focush", 0.53), ("focusx", 0.65)]
    ]


def spatial(v, part, amount, prefix, *, strength=1.0):
    """Local depth at actual sample density keeps the contact order visible."""
    from krea_camera import raster, save
    from krea_portrait import write

    x, y, a, b = limbs(v)[part]
    h, w = (b - y) * 4, (a - x) * 4
    _, q, _ = project(v, False)
    _, t, _ = mannequin()
    q[:, :2] -= [4 * x, 4 * y]
    hit, bar, z = raster(q, t, w, h)
    keep = hit >= 0
    u, vmax = np.percentile(z[keep], [0.5, 99.5])
    mask = np.zeros((h, w), np.uint8)
    mask[keep] = np.uint8(80 + 175 * np.clip((z[keep] - u) / (vmax - u), 0, 1))
    template = prepare(v, part, amount, "template" + prefix)
    g = read(template)
    c = read("rigfull")
    for key in ("control", "depth", "apply"):
        g[key] = c[key]
    g["depth"]["inputs"]["strength"] = strength
    g["guide"] = save("studyclose" + v + part, Image.fromarray(mask).convert("RGB"))
    g["sampler"]["inputs"]["model"] = ["apply", 0]
    if v.startswith("top") and part.startswith("hand"):
        g["positive"]["inputs"]["text"] = (
            "Extreme foreshortening. Looking down a raised human forearm toward the back of her hand. "
            "The fingers point away from the camera and overlap each other behind the wrist. "
            "Crisp anatomical photograph, pale skin, soft even light and light grey backdrop."
        )
    name = prefix + v + part
    write(name, g)
    return name


def depth_pilot():
    return [
        spatial(v, part, amount, prefix)
        for v, part in (
            ("quarter", "hand0"),
            ("quarter", "foot0"),
            ("topleft", "hand1"),
            ("topright", "hand1"),
        )
        for prefix, amount in [("focusdepth", 0.54), ("focusstrong", 0.76)]
    ]


def drift(a, b):
    # Signed edges on both sides. A lower value alone cannot establish
    # finger anatomy, so inspect the actual aligned native crops separately.
    def edge(m):
        return m & ~cv2.erode(np.uint8(m), np.ones((3, 3), np.uint8)).astype(bool)

    def side(x, y):
        dist = cv2.distanceTransform(
            np.uint8(~edge(y)), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        e = edge(x)
        e[:12] = e[-12:] = False
        e[:, :12] = e[:, -12:] = False
        if not e.any():
            raise ValueError("No edges")
        return dist[e]

    return np.percentile(np.r_[side(a, b), side(b, a)], [50, 90, 98]).round(3).tolist()


def texture(rgb, mask):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f")
    a = gray - cv2.GaussianBlur(gray, (0, 0), 1.8)
    b = gray - cv2.GaussianBlur(gray, (0, 0), 7)
    return [round(float(f[mask].std()), 3) for f in (a, b)]


def score(v, name):
    params = read(name)
    config = params["local"]["inputs"]
    x, y, w, h = [config[k] for k in ("x", "y", "width", "height")]
    if params["init"]["inputs"][
        "image"
    ] != "studycycle" + v + ".png" or not name.startswith("focus"):
        raise ValueError("Check local camera")
    raw = pixels(name)
    canvas = Image.open(HOME / ("cycle" + v + ".png")).convert("RGB")
    verify("cycle" + v)
    base = np.array(
        canvas.crop((x, y, x + w, y + h)).resize(
            (w * 4, h * 4), Image.Resampling.LANCZOS
        )
    )
    with Image.open(HOME / ("shape" + v + ".png")) as photo:
        prev = np.array(photo.crop((4 * x, 4 * y, 4 * (x + w), 4 * (y + h))))
    a, b = silhouette(base), silhouette(raw)
    skin = base[:, :, 0].astype(int) > base[:, :, 2].astype(int) + 20
    core = cv2.erode(np.uint8(a & b & skin), np.ones((31, 31), "uint8")) > 0
    if not core.any():
        raise ValueError("No exposed skin")
    residue, lost = tile_residual(base, raw)
    return dict(
        denoise=params["sampler"]["inputs"]["denoise"],
        iou=overlap(a, b),
        edge=drift(a, b),
        box=[x, y, x + w, y + h],
        base=texture(base, core),
        before=texture(prev, core),
        native=texture(raw, core),
        keptRMS=round(float(residue[core].std()), 3),
        rejected=round(lost, 3),
    )


def review(names):
    result = {}
    for name in names:
        input_name = read(name)["init"]["inputs"]["image"]
        view = input_name.removeprefix("studycycle").removesuffix(".png")
        if view not in CAMERAS:
            raise ValueError(f"Incorrect source {input_name}")
        row = score(view, name)
        if tuple(row["box"]) not in limbs(view).values():
            raise ValueError(f"Wrong extent {name}")
        row.update(view=view, proof=verify(name))
        print(name, row, flush=True)
        result[name] = row
    (OUT / "limbs.json").write_bytes(bank.encode(result))
    return result


if __name__ == "__main__":
    print(" ".join(pilot()))
