"""Camera-conditioned Krea latent tests. Only the single front is projected.

Neither the HM08 pose nor its projected pixels can validate facial shape.
Normals use the measured photographs in a separate experiment.
"""

from functools import lru_cache
import numpy as np
from PIL import Image
import cv2

from krea_camera import (
    CAMERAS,
    INPUT,
    HOME,
    save,
    verify,
    reference,
    read,
    project,
    mannequin,
    raster,
    interp,
    fused,
    instruction,
)
from krea_portrait import node, write
from krea_series import native, smooth


@lru_cache(maxsize=1)
def filled():
    """Include the two eyeball helpers which are separate from the body faces."""
    from h3_rig import base

    v, _, q, _, g = base.obj(base.T / "base.obj")
    xyz, t, n = mannequin()
    indices = np.vstack([q[g[k]] for k in ("helper-l-eye", "helper-r-eye")])
    ids, faces = np.unique(indices, return_inverse=True)
    eye = v[ids]
    tri = base.triangles(faces.reshape(-1, 4))
    center = np.array(
        [
            np.sign(eye[:, 0]) * 0.3075,
            np.full(len(eye), 7.284),
            np.full(len(eye), 1.245),
        ]
    ).T
    direction = eye - center
    direction /= np.maximum(0.001, np.linalg.norm(direction, axis=1)[:, None])
    return (
        np.vstack([xyz, eye]),
        np.vstack([t, tri + len(xyz)]),
        np.vstack([n, direction]),
    )


def crop(view, body, w):
    if not body.endswith(view):
        raise ValueError("Check body camera")
    verify(body)
    with Image.open(HOME / (body + ".png")) as photo:
        box = tuple(np.array(native(view)) * photo.width / 5632)
        return photo.convert("RGB").resize(
            (w, w * 5 // 4), Image.Resampling.LANCZOS, box=box
        )


@lru_cache(maxsize=3)
def face_source(other, eyes):
    # The source texture and guide visible in a frontal 1280-pixel crop.
    ref = "controlfront" if other else "flatview"
    if other and eyes:
        raise ValueError("Do not mix characters")
    image = np.array(reference(ref, True, 1280))
    if eyes:
        verify(eyes)
        from krea_register import EYES, ANCHOR, SPAN

        with Image.open(HOME / (eyes + ".png")) as im:
            if im.height * 4 != im.width * 5:
                raise ValueError("Expected a complete portrait")
            scale = im.width / 1024.0
            src = np.asarray(im.convert("RGB"))
        yy, xx = np.indices(image.shape[:2], dtype="f")
        a, b, c, d = native("front")
        rx = (((xx + 0.5) * (c - a) / 1280 + a) * 0.25 - 0.5 - EYES[0]) * ANCHOR[
            2
        ] / SPAN + ANCHOR[0]
        ry = (((yy + 0.5) * (d - b) / 1600 + b) * 0.25 - 0.5 - EYES[1]) * ANCHOR[
            2
        ] / SPAN + ANCHOR[1]
        q = cv2.remap(
            src,
            ((rx + 0.5) * scale - 0.5).astype("f"),
            ((ry + 0.5) * scale - 0.5).astype("f"),
            cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REPLICATE,
        )
        dist = ((abs(rx - 512) - 121) / 99) ** 2 + ((ry - 603) / 64) ** 2
        fade = smooth((1.0 - dist) / 0.6)[:, :, None]
        image = np.uint8(np.clip(image + (q.astype("f") - image) * fade + 0.5, 0, 255))
    return image


@lru_cache(maxsize=3)
def visible_area(other, eyes):
    from krea_consistency import silhouette

    front = silhouette(face_source(other, eyes))
    margin = cv2.distanceTransform(
        front.astype("uint8"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    return smooth((margin - 9.0) / 53.0).astype("f")


def displacement(x, y, other):
    # Difference in the registered frontal feature spacing, fading to zero
    # outside the neck and temples. Preserve the observed small asymmetry.
    if other:
        dx = x * 0.064 * smooth((0.72 - abs(x)) / 0.28)
        dy = np.interp(
            y,
            [6.0, 6.15, 6.6, 6.9, 7.3, 7.8, 8.35],
            [0, -0.013, -0.045, -0.003, 0.014, 0.026, 0],
        )
    else:
        dx = np.interp(
            y,
            [6.0, 6.28, 6.6, 6.9, 7.31, 7.8, 8.35],
            [0, 0.046, 0.048, 0.048, 0.01, 0.005, 0],
        ) * smooth((0.68 - abs(x)) / 0.2)
        dy = np.interp(
            y,
            [6.0, 6.17, 6.61, 6.88, 7.31, 7.8, 8.35],
            [0, 0.082, 0.043, 0.039, 0.004, 0.018, 0],
        )
    return dx, dy


def apron(points, normal, other, eyes="", *, sample_front=True):
    """Colour prior on the front-facing portion of the pose proxy.

    Roll, width and jaw position come from each front. The reverse side has
    no access to the face. The hairline on the control is a rough spatial
    boundary only. Edges remain uncertain.
    """
    cam, _, _ = project("front", True)
    a, b, c, d = native("front")
    x, y, z = points.T
    nx, ny, nz = normal.T
    dx, dy = displacement(x, y, other)
    col = ((x + dx) * cam.scale + cam.offset[0] - a) * 1280 / (c - a) - 0.5
    row = (-(y + dy) * cam.scale + cam.offset[1] - b) * 1600 / (d - b) - 0.5
    # Avoid OpenCV's 32767 px input limit without changing pixel alignment.
    length = len(col)

    def rect(q):
        return np.pad(np.float32(q), (0, (-length) % 1024)).reshape(-1, 1024)

    map_x, map_y = rect(col), rect(row)
    sampled = (
        cv2.remap(
            face_source(other, eyes),
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        .reshape(-1, 3)[:length]
        .astype("f")
    )
    weight = (
        smooth((z - 0.84) / 0.31)
        * smooth((y - 6.12) / 0.15)
        * smooth((0.696 - abs(x)) / 0.144)
    )
    # A nose, eye, mouth or jaw seen obliquely can carry negative normal z.
    # Suppress the deep returning surfaces, sides and rear.
    orbit = (abs(abs(x) - 0.306) < 0.165) & (abs(y - 7.286) < 0.077) & (z > 1.19)
    weight *= np.where(orbit, 1.0, smooth((nz + 0.36) / 0.72))
    # Reject background where the jaw of the reference is slightly smaller.
    weight *= cv2.remap(
        visible_area(other, eyes),
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).ravel()[:length]
    weight *= smooth((y - 6.175) / 0.19)
    if not sample_front:
        weight.fill(0)
    colour = np.float32([139, 88, 64] if other else [211, 173, 153])
    shade = 0.895 + 0.11 * np.maximum(0.0, ny * 0.1 + nz * 0.27 + 0.60)
    skin = colour * shade[:, None]
    if other:
        # Keep coverage fixed in 3D. A uniform scalp proxy frequently causes
        # a second face to be drawn on the occiput or partial hair on one side.
        top = np.interp(
            z,
            [-0.39, -0.05, 0.26, 0.56, 0.77, 0.94, 1.05, 1.23, 1.52],
            [6.8, 6.58, 6.56, 6.73, 7.04, 7.24, 7.47, 7.74, 7.96],
        )
        top += 0.43 * smooth((abs(x) - 0.54) / 0.22) * smooth((0.98 - z) / 0.48)
        hair = smooth((y - top + 0.045) / 0.09) * (
            1.0 - smooth((abs(x) - 0.724) / 0.05) * smooth((7.50 - y) / 0.08)
        )
        # Control's hair is darker than its skin and has an observed border.
        skin += hair[:, None] * (np.float32([28, 25, 26]) - skin)
    rgb = skin + (sampled - skin) * weight[:, None]
    return rgb, np.float32(weight)


def prior(view, base, other=False, eyes="", *, position=None):
    """Project the front onto the head only and return a provenance mask."""
    w, h = base.size
    if w * 5 != h * 4:
        raise ValueError("Bad crop ratio")
    xyz, t, n = filled()
    cam, _, _ = project(view, True)
    if position is not None and (position.shape != xyz.shape or other):
        raise ValueError("Check source identity and topology")
    q = cam.project(xyz if position is None else position)
    x, y, a, b = native(view)
    q[:, :2] = (q[:, :2] - [x, y]) * w / (a - x)
    hit, bar, z = raster(q, t, w, h)
    region = hit >= 0
    row = hit[region]
    pts = interp(xyz, t, row, bar[region])
    nv = interp(n, t, row, bar[region])
    frame = np.array(base, dtype="f")
    src = frame[region]
    # Keep shoulders, clothing and the outside backdrop from this camera.
    which = (pts[:, 1] > 6.0) & (abs(pts[:, 0]) < 0.97)
    skin, conf = apron(pts[which], nv[which], other, eyes)
    x, y, z = pts[which].T
    exposure = 0.845 + 0.17 * np.clip(nv[which] @ cam.R[2], 0, 1)
    strength = smooth((y - 6.01) / 0.36)
    strength *= 0.87 + 0.13 * conf
    skin *= exposure[:, None]
    src[which] += np.float32((skin - src[which]) * strength[:, None])
    frame[region] = src
    direct = np.zeros(region.shape, np.uint8)
    yy, xx = np.where(region)
    direct[yy[which], xx[which]] = np.uint8(255 * strength * conf + 0.5)
    return Image.fromarray(np.uint8(np.clip(frame + 0.5, 0, 255))), Image.fromarray(
        direct
    )


def cue(view, other):
    pose = {
        "front": "The head faces straight forward.",
        "rear": "Direct back view of the head and nape. Only the backs of both ears are visible.",
        "profile": "Strict left-facing side profile. One eye and one ear visible.",
        "right": "Strict right-facing side profile. One eye and one ear visible.",
    }.get(view, "")
    if view.startswith("low"):
        pose = "Worm's-eye view looking steeply up at the chin from below the near shoulder."
    if view.startswith("top"):
        pose = "The camera looks steeply down at the crown and back of the head from behind. Only one ear is visible."
    subject = (
        "Same middle aged adult athlete, deep brown complexion and very short black hair."
        if other
        else "Same 22-year-old adult woman, fully bald, entirely bare eyebrows and eyelids, light natural freckles."
    )
    return " ".join(
        (
            pose,
            subject,
            "Opaque blue racing swimsuit. Soft even fill light against grey. Colour photograph.",
        )
    )


def prepare(
    prefix,
    view,
    *,
    other=False,
    w=1280,
    amount=0.52,
    edge=640,
    body=None,
    use_projection=True,
    correct=True,
    eyes="",
    gain=1.0,
    steps=8,
    spatial=None,
):
    if view not in CAMERAS or w % 64 or not 0.1 <= amount <= 0.95:
        raise ValueError("Check camera parameters")
    label = prefix + view
    role = "b" if other else "a"
    orig = body or ("cycleb" if other else "cycle") + view
    if not orig.endswith(view):
        raise ValueError("Check body")
    g = read(("newcut" if other else "detail") + view)
    # A fresh graph with each new source, no previous camera or sampling state.
    portrait = Image.fromarray(face_source(other, eyes)).resize(
        (w, w * 5 // 4), Image.Resampling.LANCZOS
    )
    g["source"] = save(f"studyfixed{role}{eyes}{w}", portrait)
    guide = f"studypose{'fit' if correct else 'raw'}{view}{w}"
    path = INPUT / (guide + ".png")
    if not path.exists():
        save(guide, fused(view, True, w, clamp=correct))
    g["guide"] = node("LoadImage", image=path.name)
    mode = "mapped" if use_projection else "crop"
    first = f"study{mode}{orig}{eyes}{w}"
    path = INPUT / (first + ".png")
    if not path.exists():
        img = crop(view, orig, w)
        if use_projection:
            img, mask = prior(view, img, other, eyes)
            save(first + "mask", mask)
        save(first, img)
    g["start"] = node("LoadImage", image=path.name)
    g["positive"]["inputs"].update(
        prompt=instruction(view, cue(view, other)), reference_max_edge=edge
    )
    g["sampler"]["inputs"].update(denoise=amount, steps=steps)
    g["adapter"]["inputs"]["strength"] = gain
    if spatial is not None:
        g["space"] = node(
            "Krea2AnyglesLoadLoRA",
            model=["base", 0],
            lora_name=g["adapter"]["inputs"]["lora_name"],
            strength=spatial,
        )
        g["patch"]["inputs"]["anygles_projection"] = ["space", 1]
    write(label, g)
    return label


def pilot():
    names = []
    for v in ("front", "quarter", "lowleft", "topright", "rear", "profile"):
        for prefix, other, w, amount in [
            ("fixed", False, 1280, 0.44),
            ("fixedb", True, 1024, 0.48),
        ]:
            names.append(prepare(prefix, v, other=other, w=w, amount=amount))
        if v in ("lowleft", "topright"):
            names.append(
                prepare("guidefix", v, w=1280, amount=0.53, use_projection=False)
            )
            names.append(
                prepare(
                    "guidefixb",
                    v,
                    w=1024,
                    other=True,
                    amount=0.72,
                    use_projection=False,
                )
            )
    return names


if __name__ == "__main__":
    print(" ".join(pilot()))
