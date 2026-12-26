"""Low-resolution, clothed, independent tests of scalp and illumination control."""

from krea_fit import node
from krea_fit_depth import fixed

BARE = (
    "Bald head. Full alopecia universalis. An adult woman aged twenty-two with a completely bald head. "
    "Smooth fair skin continuously covering her entire scalp, brow ridges and eyelid margins. "
    "Tiny faint freckles scattered irregularly over her entire head, denser on her nose and cheeks. "
)
LIGHT = (
    "Diffuse albedo capture in a completely enclosing white light sphere. Very flat bright exposure. "
    "The underside of the chin, eye sockets and sides of the head are as bright as the forehead. "
    "A uniform pure white field behind her. High-key, cross-polarised, shadowless colour photograph. "
)
FACE = (
    "Northern Irish, pale skin, soft round face with full rosy cheeks, soft chin, straight nose, "
    "large clear emerald green eyes, very full soft pink lips with a thick upper lip, a defined Cupid's bow "
    "and a rounded lower lip. Her lips meet gently with a hint of a smile. Natural fine pores."
)
AVOID = (
    "Thick dark flowing hair, hairline, wig, hair bun, dark stubble, brown eyebrows, black eyelashes, "
    "thick mascara, eyeliner, makeup, jewellery, dark shadows, side lighting, gradient backdrop, "
    "dramatic lighting, shiny skin, hard shadows on the ground, rim light, glossy render."
)
CAMERA = {
    "front": "Straight on, facing the viewer squarely, head level.",
    "rightquarter": "Three-quarter view facing to the right, gaze straight ahead away from the viewer.",
    "right": "Strict right-facing profile, one eye and one ear visible.",
    "lowright": "Seen from below at a diagonal, looking up at the underside of her jaw and nose.",
    "topright": "Looking down on the crown and back of her head from behind.",
    "rear": "From behind, back of her head and both ears visible.",
}


def study(view, *, head=False, cfg=1.5, original=False, strength=1.0):
    g = fixed(view, bare=True)
    if not 1.0 <= cfg <= 2 or not 0.45 <= strength <= 1.15:
        raise ValueError("Check lighting test")
    if original and head:
        raise ValueError("Original framing is full length")
    if head:
        ph = g["guide"]["inputs"]
        ph["image"] = ph["image"].replace("studyfitdepth", "studyfitdepthhead")
        framing = "Close clinical photograph of the entire head and neck. She wears a matte teal crew neck T-shirt. "
    else:
        framing = (
            "One full length colour photograph. She wears a matte opaque teal tank top and matching mid-thigh cycling shorts. "
            "She stands upright, feet apart, arms lowered away from the body, relaxed fingers. "
        )
    if not original:
        detail = (
            FACE
            if view not in ("topright", "rear")
            else "Both ears exposed, smooth round scalp, fine freckles continuing down the nape."
        )
        g["positive"]["inputs"]["text"] = (
            BARE + framing + CAMERA[view] + " " + LIGHT + detail
        )
    g["depth"]["inputs"]["strength"] = strength
    if cfg != 1.0:
        g["negative"] = node("CLIPTextEncode", clip=["clip", 0], text=AVOID)
        g["sampler"]["inputs"]["cfg"] = cfg
    return g


def lighting():
    return {
        "dtm1": study("rightquarter", original=True),
        "dtm2": study("rightquarter"),
        "dtm3": study("rightquarter", cfg=1.8),
        "dtm4": study("rightquarter", head=True),
        "dtm5": study("front", head=True),
        "dtm6": study("front", head=True, strength=0.65),
    }


def staged(view, end, *, head=True, strength=0.70, cfg=1.25):
    from krea_fit_stage import split

    g = study(view, head=head, strength=strength, cfg=cfg)
    if head:
        frame = "Close up of the entire smooth round head and neck. A teal crew-neck T-shirt. "
    else:
        frame = (
            "Full length. A fitted opaque matte teal tank and matching opaque mid-thigh cycling shorts. "
            "Arms lowered at the sides, relaxed hands, bare feet a little apart. "
        )
    camera = CAMERA[view] + " "
    initial = (
        "A studio photograph of a completely bald adult female store mannequin. "
        + frame
        + camera
        + "Light flesh coloured resin, rounded bald head with smooth skin and exposed ears. "
        "Light grey backdrop. Flat illumination from every direction."
    )
    face = (
        "Soft round face with full rosy cheeks, soft chin, straight nose. "
        "Large natural light green irises with dark pupils. Very full soft pink lips, thick upper lip with a defined Cupid's bow and a rounded lower lip, closed with a slight smile. "
        if view not in ("topright", "rear")
        else "Her entire bald crown and the smooth back of her head are visible. "
    )
    portrait = (
        "An unretouched photograph of a completely bald 22-year-old Northern Irish woman with a fit curvy build. "
        + frame
        + camera
        + "Completely hairless with smooth skin over the brow bones and bare pink eyelid edges. "
        "Tiny scattered cinnamon freckles on her entire pale scalp, forehead, face and neck. "
        + face
        + "Crisp pores and fine skin texture. Diffuse frontal flash, white fill from all sides and beneath the chin, light grey background."
    )
    g["positive"]["inputs"]["text"] = portrait
    g["negative"]["inputs"]["text"] = (
        "Black hair, eyebrows, mascara, lashes, dark hairline, wig, jewellery. "
        "Plastic mannequin, painted eyes, glassy eyes, plastic pores, dramatic shadows."
    )
    g = split(g, end)
    g["initial"] = node("CLIPTextEncode", clip=["clip", 0], text=initial)
    g["blank"] = node("ConditioningZeroOut", conditioning=["initial", 0])
    g["early"]["inputs"].update(positive=["initial", 0], negative=["blank", 0], cfg=1.0)
    return g


def smooth():
    return {
        "dth2": staged("front", 2),
        "dth3": staged("front", 3),
        "dth4": staged("front", 4),
        "dth3q": staged("rightquarter", 3),
        "dth3l": staged("lowright", 3),
        "dth3f": staged("rightquarter", 3, head=False, strength=1.0),
        "dth4f": staged("rightquarter", 4, head=False, strength=1.0),
        "dth4u": staged("lowright", 4, head=False, strength=1.0),
    }
