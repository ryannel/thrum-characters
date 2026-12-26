"""Camera tests on individual, fully clothed adult proposals. No source photos."""

from functools import lru_cache
import cv2
import numpy as np
from h3_pose_study import source, scene, body, raster
from krea_fit import node, exact
from krea_fit_depth import RING, VIEWS, fixed
from krea_real_pod import INPUT


def ramp(value, a, b):
    v = np.clip((value - a) / (b - a), 0, 1)
    return v * v * (3 - 2 * v)


@lru_cache(maxsize=12)
def outline(other=False, bust=0.90, slope=0.33):
    """Reshape one rest mesh per adult in 3D, before any camera projections."""
    if not 0.0 <= slope <= 0.55 or not 0 <= bust <= 1.35:
        raise ValueError("Check shape range")
    xyz, _ = body("relaxed", -18, -40, 10, 2)
    _, _, j, w, _ = source()
    x, y, z = xyz.T
    arm = np.array([any(t in k for t in ("Arm", "Hand", "Elbow")) for k in j])
    limb = np.clip(w[:, arm].sum(1) / w.sum(1), 0, 1)
    trunk = 1 - limb
    front = ramp(z, 0.22, 1.48)
    rear = ramp(-z, -0.24, 0.90)
    radius = np.abs(x)
    clavicle = trunk * ramp(radius, 0.58, 2.0) * ramp(y, 3.8, 5.6)
    arch = limb + clavicle
    q = xyz.copy()
    # Respect the bone chain by moving the entire arm from its root.
    q[:, 1] -= slope * arch
    q[:, 0] -= np.sign(x) * (0.12 if other else 0.17) * arch
    q[:, 2] += 0.08 * arch
    # Narrow the stance below the pelvis, keeping foot size and the toe angles.
    q[:, 0] -= np.sign(x) * 0.68 * ramp(-y, 0.1, 7.2) * trunk
    # Offset the lower ribs and abdominal plane less than the anterior chest.
    upper = np.exp(-(((y - 3.93) / 0.84) ** 2) - ((radius - 0.64) / 0.86) ** 4)
    waist = np.exp(-(((y - 2.42) / 0.73) ** 2))
    belly = np.exp(-(((y - 1.10) / 0.97) ** 2))
    seat = np.exp(-(((y - 0.06) / 1.14) ** 2))
    side = np.exp(-(((y - 0.10) / 1.62) ** 2))
    if other:
        q[:, 0] += trunk * x * (0.04 * waist + 0.015 * side)
        q[:, 2] += trunk * (front * (0.13 * upper - 0.06 * belly) - rear * 0.04 * seat)
    else:
        q[:, 0] += trunk * x * (0.073 * side - 0.061 * waist + 0.085 * upper)
        q[:, 2] += trunk * (
            front * (bust * upper - 0.14 * waist - 0.075 * belly) - rear * 0.27 * seat
        )
        q[:, 1] -= trunk * front * 0.13 * upper
    return q


def project(view, other=False, bust=0.90, slope=0.33, head=0, width=768):
    """Use the same camera as the original turn. Optional yaw bias is a diagnostic."""
    if view not in RING or width % 32 or not 0 <= head <= 25:
        raise ValueError(view)
    raw, _ = body("relaxed", -18, -40, 10, 2)
    yaw, tilt = VIEWS[view]
    camera = (yaw, -45 if tilt < 0 else tilt)
    cam, base, w, h = scene(raw, camera, width)
    center = np.array([w / 2, h / 2])
    z = base[:, 2]
    pivot = (z.max() + z.min()) / 2
    uv = (base[:, :2] - center) / (1.0 - (base[:, 2:3] - pivot) / 48.0)
    stretch = np.min(center * 1.77 / np.ptp(uv, axis=0))
    offset = (uv.min(0) + uv.max(0)) / 2
    xyz = outline(other, bust, slope)
    if head and abs(yaw) == 45:
        angle = np.deg2rad(-head * np.sign(yaw)) * ramp(xyz[:, 1], 5.54, 6.34)
        x, _, z = xyz.T
        xyz = xyz.copy()
        xyz[:, 0] = np.cos(angle) * x + np.sin(angle) * (z - 0.37)
        xyz[:, 2] = -np.sin(angle) * x + np.cos(angle) * (z - 0.37) + 0.37
    q = cam.project(xyz)
    q[:, :2] = center + stretch * (
        (q[:, :2] - center) / (1.0 - (q[:, 2:3] - pivot) / 48.0) - offset
    )
    return q, w, h


@lru_cache(maxsize=84)
def surface(view, other=False, bust=0.90, slope=0.33, head=0, width=768):
    q, w, h = project(view, other, bust, slope, head, width)
    _, triangles, *_ = source()
    hit, _, depth = raster(q, triangles, w, h)
    show = hit >= 0
    values = depth[show]
    img = np.zeros((h, w), np.uint8)
    img[show] = np.rint(105 + 150 * (values - values.min()) / np.ptp(values))
    ok, b = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Depth guide failed")
    return b.tobytes()


def wording(view, other):
    yaw, tilt = VIEWS[view]
    side = "right" if yaw < 0 else "left"
    angle = {
        0: "Full length straight on photograph, facing the camera directly.",
        45: f"Candid full-length photograph of a woman turned away from us to the {side}, front three-quarter view. Three-quarter profile of her face looking away to the {side}. Near ear visible, eyes looking far off the {side} edge of the photo. Her head faces exactly where her chest and feet point.",
        90: f"Exact full length side profile, facing {side}. Only one eye and one ear visible. She looks into the distance to the {side}.",
        135: f"Seen from high behind on a diagonal, facing away to the {side}. We see her entire back, crown and shoulders. She faces away.",
        180: "Full length, seen from directly behind. She faces away, showing the back of her head.",
    }[abs(yaw)]
    if tilt < 0:
        angle = f"Worm's-eye view from below, through a sheet of glass. We see the soles of both feet, undersides of hands and chin. Her entire body is facing diagonally to the {side}, gazing straight along the horizon, chin held high above us."
    person = (
        "An athletic woman of thirty-six with deep brown skin and short tightly curled black hair."
        if other
        else "A fit curvy 22-year-old Northern Irish woman with a very full bust, narrow waist, rounded hips and strong legs. Fair freckled skin, copper-red hair in a loose high bun."
    )
    features = (
        (
            "Her face is oval with a broad nose and high cheekbones."
            if other
            else "Full rosy cheeks, soft round face, straight nose, full pink lips."
        )
        if not tilt and abs(yaw) <= 90
        else ""
    )
    wear = "She wears a matte opaque teal fitted tank crop top with matching mid-thigh bike shorts. Shoulders sloping down naturally into her arms, hands relaxed with fingers apart, feet flat."
    camera = "Level camera at hip height." if not tilt else ""
    return " ".join(
        filter(
            None,
            [
                angle,
                person,
                wear,
                features,
                camera,
                "Diffuse ambient light filling every shadow. Isolated against plain light grey. Unretouched photograph, natural fine skin texture.",
            ],
        )
    )


def split(g, stop):
    """Remove depth conditioning after the first N sampling steps."""
    if not 0 < stop < 8:
        raise ValueError(stop)
    p = dict(g["sampler"]["inputs"])
    seed = p.pop("seed")
    del p["denoise"]
    p.update(
        noise_seed=seed,
        add_noise="enable",
        start_at_step=0,
        end_at_step=stop,
        return_with_leftover_noise="enable",
    )
    g["early"] = node("KSamplerAdvanced", **p)
    p.update(
        model=["base", 0],
        add_noise="disable",
        latent_image=["early", 0],
        start_at_step=stop,
        end_at_step=8,
        return_with_leftover_noise="disable",
    )
    g["sampler"] = node("KSamplerAdvanced", **p)
    return g


def candidate(
    view,
    write,
    *,
    other=False,
    bust=0.90,
    slope=0.33,
    head=0,
    stop=8,
    strength=1.0,
    word=True,
    cfg=1.0,
    seed=707,
    width=768,
):
    g = fixed(view, other=other)
    token = f"studyq{'b' if other else 'a'}{view}_{round(bust * 100)}_{round(slope * 100)}_{head}_{width}.png"
    exact(INPUT / token, surface(view, other, bust, slope, head, width), write)
    g["guide"]["inputs"]["image"] = token
    g["latent"]["inputs"].update(width=width, height=width * 3 // 2)
    g["depth"]["inputs"]["strength"] = strength
    if word:
        g["positive"]["inputs"]["text"] = wording(view, other)
    if cfg > 1:
        avoid = (
            "looking at us, eye contact, head turning towards viewer, looking at camera, looking down, "
            if view != "front"
            else ""
        )
        g["negative"] = node(
            "CLIPTextEncode",
            clip=["clip", 0],
            text=avoid
            + "shrugged shoulders, square shoulders, mannequin, artificial CGI, shiny plastic, side lighting, cast shadows, extra head, duplicate face, double exposure, collage, very short legs",
        )
    g["sampler"]["inputs"].update(cfg=cfg, seed=seed)
    return split(g, stop) if stop < 8 else g


def trials(tag, write):
    def make(view="rightquarter", **kw):
        return candidate(view, write, **kw)

    if tag == "shoulder":
        return {
            "sa": make(word=False),
            "sb": make(),
            "sc": make(stop=5),
            "sd": make(cfg=1.38),
            "se": make(head=14),
            "sf": make("front"),
            "sg": make("right"),
        }
    if tag == "stress":
        return {
            "sh": make("lowright"),
            "si": make("quarter"),
            "sj": make("front", other=True),
            "sk": make(other=True),
            "sl": make("right", other=True),
        }
    raise ValueError(tag)
