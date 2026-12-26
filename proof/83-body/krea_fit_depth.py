"""Private camera rehearsal. A rendered depth guide fixes the projection of a mannequin."""

from functools import lru_cache

import cv2
import numpy as np

from krea_fit import node
from krea_fit_angles import pilot
from krea_fit_pose import VIEWS
from h3_pose_study import source, scene, body, raster

MODEL = "depth-control-lora.safetensors"
TEN = tuple(VIEWS)[:10]
RING = (
    "rightquarter",
    "right",
    "lowright",
    "topright",
    "rear",
    "topleft",
    "lowleft",
    "profile",
    "quarter",
    "front",
)


def build_form(xyz, *, seat=0.39, bust=0.42, taper=0.035):
    """Alternative 3D mannequin. Keep hands, head, legs and camera origins fixed."""
    if seat not in (0.25, 0.39, 0.53):
        raise ValueError("Check seat offset")
    if bust not in (0.28, 0.42, 0.56) or taper not in (-0.045, 0.035, 0.115):
        raise ValueError("Check torso offset")
    _, _, j, w, _ = source()
    limb = np.array([any(token in k for token in ("Arm", "Hand", "Elbow")) for k in j])
    trunk = np.clip(1.0 - w[:, limb].sum(1) / w.sum(1), 0, 1)
    x, y, z = xyz.T
    front = np.clip((z - 0.18) / 1.04, 0, 1)
    rear = np.clip((0.3 - z) / 1.04, 0, 1)
    upper = np.exp(-(((y - 3.85) / 0.82) ** 2)) * np.exp(
        -(((np.abs(x) - 0.58) / 0.85) ** 4)
    )
    waist = np.exp(-(((y - 2.5) / 0.67) ** 2))
    hips = np.exp(-(((y - 0.3) / 1.25) ** 2))
    belly = np.exp(-(((y - 1.15) / 0.75) ** 2))
    result = xyz.copy()
    result[:, 0] += x * trunk * (0.095 * hips - taper * waist + 0.045 * upper)
    result[:, 2] += trunk * (
        front * (bust * upper + 0.13 * belly - 0.09 * waist) - rear * seat * hips
    )
    return result


TORSO = {
    "less": ({"bust": 0.28}, ("rightquarter", "right")),
    "more": ({"bust": 0.56}, ("rightquarter", "right")),
    "relax": ({"taper": -0.045}, ("rightquarter", "front")),
    "draw": ({"taper": 0.115}, ("rightquarter", "front")),
}


def projection(view, width=768):
    head = view.startswith("head")
    view = view.removeprefix("head")
    seat = 0.39
    modifiers = {}
    for label, (values, supported) in TORSO.items():
        if view.startswith(label):
            view = view.removeprefix(label)
            if head or view not in tuple("freeform" + v for v in supported):
                raise ValueError("Check torso camera")
            modifiers = values
            break
    for label, amount in (("trim", 0.25), ("round", 0.53)):
        if view.startswith(label):
            view = view.removeprefix(label)
            if head or view not in ("freeformright", "freeformrightquarter"):
                raise ValueError("Check single feature camera")
            seat = amount
            break
    gentle = view.startswith("gentle")
    view = view.removeprefix("gentle")
    free = view.startswith("free")
    view = view.removeprefix("free")
    shaped = view.startswith("form")
    view = view.removeprefix("form")
    if view not in VIEWS or width != 768:
        raise ValueError("Check relaxed camera")
    xyz, _ = (
        body("relaxed", -18, -40, 10, 2) if free else body("relaxed", -30, -37, 10, 2)
    )
    _, triangles, *_ = source()
    if gentle and (not free or not view.startswith("low")):
        raise ValueError("Check upward diagonal")
    camera = (VIEWS[view][0], -45) if gentle else VIEWS[view]
    cam, q, w, h = scene(xyz, camera, width)
    center = np.array([w / 2, h / 2])
    z = q[:, 2]
    pivot = (z.max() + z.min()) / 2
    uv = (q[:, :2] - center) / (1.0 - (q[:, 2:3] - pivot) / 48.0)
    stretch = np.min((center * 1.77) / np.ptp(uv, axis=0))
    offset = (uv.min(0) + uv.max(0)) / 2
    if shaped:
        q = cam.project(build_form(xyz, seat=seat, **modifiers))
        uv = (q[:, :2] - center) / (1.0 - (q[:, 2:3] - pivot) / 48.0)
    q[:, :2] = center + stretch * (uv - offset)
    if head:
        # Reframe the same camera at the mesh, before rasterisation. No
        # generated image is cropped or fed back into a second sampler.
        skull = q[xyz[:, 1] > 6.15, :2]
        zoom = min(w * 0.79, h * 0.69 * np.ptp(skull[:, 0]) / np.ptp(skull[:, 1]))
        zoom /= np.ptp(skull[:, 0])
        anchor = np.array(
            [skull[:, 0].min() + np.ptp(skull[:, 0]) / 2, skull[:, 1].min()]
        )
        q[:, :2] = (q[:, :2] - anchor) * zoom + np.array([w / 2, h * 0.085])
    return q, triangles, w, h


def visibility(view):
    q, triangles, w, h = projection(view)
    _, _, j, weights, parts = source()

    def has(tokens):
        indexes = [i for i, k in enumerate(j) if any(s in k for s in tokens)]
        return (weights[:, indexes].sum(1) / weights.sum(1))[triangles].mean(1) > 0.55

    arms = has(("Arm", "Hand", "Elbow"))
    hands = has(("Hand",))
    _, _, body_z = raster(q, triangles, w, h)
    hit, _, chin_z = raster(q, triangles[parts["chin"]], w, h)
    chin = hit >= 0
    visible = chin & (body_z - chin_z < 0.01)
    hand = raster(q, triangles[hands], w, h)[0] >= 0
    trunk = raster(q, triangles[~arms], w, h)[0] >= 0
    return dict(
        chinProjected=int(chin.sum()),
        chinVisible=int(visible.sum()),
        handsProjected=int(hand.sum()),
        handsOverBody=int((trunk & hand).sum()),
    )


@lru_cache(maxsize=48)
def surface(view, width):
    q, triangles, w, h = projection(view, width)
    hit, _, depth = raster(q, triangles, w, h)
    visible = hit >= 0
    values = depth[visible]
    out = np.zeros((h, w), np.uint8)
    out[visible] = np.rint(105 + 150 * (values - values.min()) / np.ptp(values))
    ok, encoded = cv2.imencode(".png", out)
    if not ok:
        raise ValueError("Check guide")
    return encoded.tobytes()


def depth(view, *, other=False, strength=1.0, form=False):
    if not 0.0 < strength <= 1.25:
        raise ValueError("Check depth strength")
    g = pilot(view, other=other, text_only=True)
    projection = ("form" if form else "") + view
    g["guide"] = node("LoadImage", image=f"studyfitdepth{projection}768.png")
    g["control"] = node(
        "Krea2ControlImageEncode",
        control_image=["guide", 0],
        vae=["vae", 0],
        resize="match_latent_size",
        latent=["latent", 0],
        upscale_method="lanczos",
        crop="disabled",
        channel_mode="grayscale",
        normalize="per_image_minmax",
        invert=False,
        batch_mode="independent_images",
    )
    g["depth"] = node(
        "Krea2ControlLoRALoader", model=["base", 0], lora_name=MODEL, strength=strength
    )
    g["apply"] = node(
        "Krea2ControlApply", model=["depth", 0], control_latent=["control", 0]
    )
    g["sampler"]["inputs"]["model"] = ["apply", 0]
    return g


def separated(view, other=False):
    g = depth(view, other=other, form=not other)
    image = g["guide"]["inputs"]
    image["image"] = image["image"].replace("studyfitdepth", "studyfitdepthfree")
    words = g["positive"]["inputs"]
    text = words["text"].replace(
        "Her arms hang by her sides.",
        "Her arms hang a little away from the torso with relaxed fingers and a gap beside each thigh.",
    )
    if view.startswith("low"):
        i = text.index("She has a")
        j = text.index("She wears a soft muted teal")
        hair = (
            "Short black curls, dark brown skin."
            if other
            else "Vivid copper hair in a bun. Freckled pale Irish skin."
        )
        text = (
            text[:i]
            + hair
            + " "
            + text[j:].split("Her face")[0]
            + "One single full figure against a diffuse white background. Sharp from the feet to her distant chin. Soft even illumination from all sides."
        )
    words["text"] = text
    g["negative"]["inputs"]["text"] = (
        "double exposure, duplicate people, two heads, extra face, close-up insert, blurry feet, strong shadows, "
        + g["negative"]["inputs"]["text"]
    )
    return g


def steep(view, other=False, level=1.15):
    """Keep the separated rig and original camera wording. Compare strength only."""
    g = depth(view, other=other, form=not other, strength=level)
    g["guide"] = separated(view, other)["guide"]
    return g


def studio(view, other=False, *, bare=False):
    """Keep the geometry, restoring the concise scan wording and stock guidance."""
    g = depth(view, other=other, form=not other)
    g["guide"] = separated(view, other)["guide"]
    yaw, tilt = VIEWS[view]
    facing = {
        0: "straight front",
        45: "front three-quarter facing left",
        90: "strict left-facing profile",
        135: "back three-quarter facing away to the left",
        180: "direct rear, facing away",
    }[abs(yaw)]
    if yaw < 0:
        facing = facing.replace("left", "right")
    camera = (
        "worm's-eye view through transparent glass underneath, looking up at the soles of her feet, underside of her hands and chin"
        if tilt < 0
        else "bird's eye view looking steeply down at the crown of her head, shoulders, back and heels"
        if tilt > 0
        else "camera at hip height, lens horizontal"
    )
    person = (
        "An adult woman of thirty-six with deep brown skin."
        if other
        else "An adult woman of twenty-two with fair freckled Irish skin."
    )
    hair = (
        "Short tightly curled black hair."
        if other
        else "Vivid copper-red hair in a loose high bun."
    )
    if bare:
        hair = "She has alopecia universalis, a completely bald smooth scalp, bare brow ridges, bare eyelids and clear exposed ears."
    face = (
        "Oval face, high cheekbones, broad nose and brown eyes."
        if other
        else "Soft round face, full cheeks, straight nose, large emerald green eyes, very full pink Cupid's bow lips, fine freckles, a slight closed-mouth smile."
    )
    if abs(yaw) >= 135:
        face = "The back of her head is visible."
    g["positive"]["inputs"]["text"] = " ".join(
        (
            person,
            hair,
            f"Full length studio scan photograph, {facing}, {camera}.",
            "She wears a fitted matte opaque teal athletic crop tank with matching mid-thigh bike shorts. Feet apart, arms down with relaxed hands, fingers open.",
            face,
            "Even ambient illumination from the entire sphere including below, shadowless cross polarized studio photography. Isolated against solid uniform light grey, floating in empty space. Sharp natural skin texture.",
        )
    )
    g["negative"] = node("ConditioningZeroOut", conditioning=["positive", 0])
    g["sampler"]["inputs"]["cfg"] = 1.0
    return g


def fixed(view, other=False, *, bare=False):
    g = studio(view, other, bare=bare)
    if view.startswith("low"):
        ph = g["guide"]["inputs"]
        ph["image"] = ph["image"].replace(
            "studyfitdepthfree", "studyfitdepthgentlefree"
        )
    if bare:
        ph = g["positive"]["inputs"]
        ph["text"] = (
            "A bald woman aged thirty-six with deep brown skin. "
            if other
            else "A bald woman aged twenty-two with pale Irish skin and fine freckles. "
        ) + (
            "She has alopecia universalis, a completely hairless smooth scalp from her forehead over the round dome of her skull down to her neck, absent eyebrows and bare eyelids. Full length medical scan photograph, "
            + ph["text"].split("Full length studio scan photograph, ", 1)[1]
        )
    return g


def turns():
    if len(RING) != 10 or set(TEN) != set(RING):
        raise ValueError("Check camera order")
    return {
        f"dt{who}{run}{view}": fixed(view, other=who == "b")
        for run in (0, 1)
        for who in ("a", "b")
        for view in RING
    }


def seat_only():
    cases = {}
    for label in ("trim", "round"):
        for view in ("rightquarter", "right"):
            graph = fixed(view)
            guide = graph["guide"]["inputs"]
            guide["image"] = guide["image"].replace(
                "depthfree", "depth" + label + "free"
            )
            cases["dt" + label + view] = graph
    return cases


def torso_only():
    cases = {}
    for label, (_, views) in TORSO.items():
        for view in views:
            g = fixed(view)
            guide = g["guide"]["inputs"]
            guide["image"] = guide["image"].replace(
                "depthfree", "depth" + label + "free"
            )
            cases["dt" + label + view] = g
    return cases


WORDS = {
    "seat": ("She has a big round butt.", ("rightquarter", "right")),
    "bust": ("She has a very full bust.", ("rightquarter", "right")),
    "waist": ("She has a small, defined waist.", ("rightquarter", "front")),
}


def words_only():
    cases = {}
    for label, (phrase, views) in WORDS.items():
        for view in views:
            g = fixed(view)
            prompt = g["positive"]["inputs"]
            prompt["text"] = prompt["text"].replace(
                "Irish skin. ", "Irish skin. " + phrase + " ", 1
            )
            if prompt["text"].count(phrase) != 1:
                raise ValueError("Check isolated cue")
            cases["dtword" + label + view] = g
    return cases


def new_seed():
    cases = {}
    for who in ("a", "b"):
        for view in RING:
            g = fixed(view, other=who == "b")
            g["sampler"]["inputs"]["seed"] = 708
            cases[f"dt{who}2{view}"] = g
    return cases
