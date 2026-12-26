"""Camera pilots on the relaxed design. Only the projected joints reach ComfyUI."""

from krea_fit import make, node
from krea_fit_regions import crosscheck

ANGLES = {
    "rightquarter": "A front three-quarter view facing to the right, at a forty-five degree angle.",
    "quarter": "A front three-quarter view facing to the left, at a forty-five degree angle.",
    "right": "A strict side profile facing right.",
    "profile": "A strict side profile facing left.",
    "front": "Looking at her from directly in front.",
    "rear": "Directly behind her, looking at her back and heels. She faces away.",
    "lowright": "A very low angle photograph from beneath her feet, looking steeply up at her from the front right diagonal. The camera looks up 55 degrees. Both soles and the underside of her jaw are in view, her forehead recedes. She faces towards the right.",
    "lowleft": "A very low angle photograph from beneath her feet, looking steeply up at her from the front left diagonal. The camera looks up 55 degrees. Both soles and the underside of her jaw are in view, her forehead recedes. She faces towards the left.",
    "topright": "A high bird's eye photograph from above and behind on the right, looking down 55 degrees. Her hair, the top of her shoulders, her back and heels are visible. She looks away towards the right.",
    "topleft": "A high bird's eye photograph from above and behind on the left, looking down 55 degrees. Her hair, the top of her shoulders, her back and heels are visible. She looks away towards the left.",
}


def pilot(view, *, other=False, strength=1.0, text_only=False):
    base = crosscheck(other)
    words = base["positive"]["inputs"]["text"]
    who = (
        "A tall,"
        + words.split("A tall,", 1)[1].split(" standing on a wooden floor", 1)[0]
    )
    identity = words.split("completely unretouched.")[0].split(
        "distinct film grain texture, unretouched. "
    )[1]
    if view.startswith("top") or view == "rear":
        # No request for a visible face when the camera is behind her.
        identity = (
            (
                "Short tightly curled black hair cropped above her ears. "
                if other
                else "Vivid copper-red hair in a loose messy bun on top of her head. "
            )
            + "She wears "
            + identity.split("She wears ", 1)[1]
            .split("Her face stays")[0]
            .split("Her face is naturally")[0]
        )
    prompt = " ".join(
        (
            ANGLES[view],
            "One full-length colour photograph of a single adult woman. " + who + ".",
            "Standing upright at ease. Her arms hang by her sides. Her feet are flat and a little apart. The head follows the torso. Frame the whole person from her hair to her bare feet, leaving a clear margin.",
            identity,
            "A matte off-white infinity sweep, bright diffuse light from all directions. A detailed unretouched studio photograph.",
        )
    )
    g = make(
        view="still" + view,
        weight=0 if text_only else strength,
        width=768,
        seed=707,
        prompt=prompt,
    )
    if text_only:
        g["negative"] = base["negative"]
    else:
        g["negative"] = node(
            "TextEncodeKrea2OstrisEdit",
            **dict(g["positive"]["inputs"], prompt=base["negative"]["inputs"]["text"]),
        )
    g["sampler"]["inputs"]["cfg"] = 1.5
    return g


def glass(view, strength):
    """Make the level floor and gravity explicit without changing the guide."""
    g = pilot(view, strength=strength, text_only=not strength)
    ph = g["positive"]["inputs"]
    key = "prompt" if strength else "text"
    if view == "lowright":
        lead = (
            "Shot through a transparent glass floor. The camera is well below the floor, "
            "pointing up at an angle from her front right. Both bare feet pressed flat against "
            "the clear glass. Two soles visible through the glass. Her legs are straight and "
            "parallel with her weight equally on both feet. She stands perfectly still in a "
            "neutral stance looking straight ahead towards the right side of the picture. "
            "The underside of her chin and nose are visible. A plain white ceiling beyond her."
        )
    elif view == "topright":
        lead = (
            "From the ceiling looking steeply down at a woman standing perfectly still facing away "
            "from the camera, slightly to the right. Her straight legs are parallel. Her arms are "
            "straight down along her sides. Both hands relaxed beside her thighs. Both feet side "
            "by side on a level white floor. A view of her crown, shoulder tops and back."
        )
    else:
        raise ValueError("Check platform view")
    ph[key] = (
        ph[key]
        .replace(ANGLES[view], lead)
        .replace("A matte off-white infinity sweep,", "An evenly lit white studio,")
    )
    return g
