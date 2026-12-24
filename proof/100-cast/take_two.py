"""Camera presets for a lean build. Compare two opaque, non-compressive fits."""

from edit import edit, POSE, STUDIO
from turn100 import say, COVER, LENS, SIZE, camera, SAME
from fields100 import VIEWS

ADHESIVE = "She wears an opaque cobalt-blue strapless, stick-on two-piece swimsuit. The top has two separate unpadded adhesive swim cups, each fully covering one breast, conforming closely to its natural weight and curvature. The matching high-cut strapless swim briefs have a full front panel and a full seat panel joined underneath. All panels are solid matte blue, thin, seamless, smooth and flush with her skin. No shoulder straps, back band, side ties, strings, waistband, lift, padding or compression."
KEEP = "Keep her exact opaque cobalt-blue adhesive swimsuit, including both strapless full cups and matching full-coverage high-cut strapless briefs. The shoulder blades, spine and outer hips stay free of straps or bands."
REGULAR = "Keep her exact opaque cobalt-blue two-piece swimsuit with full cups, slim straps and full briefs."
EXACT = "Keep her precise build, weight distribution, waist, chest, hips, leg proportions and natural contours exactly as shown in <Picture 1>."


def stand(
    key,
    body,
    face,
    profile,
    *,
    stick=True,
    size=SIZE,
    seed=12346,
    stance=POSE,
):
    a = "The 36-year-old woman in <Picture 1> is <Subject 1>. Use <Picture 1> for the body, <Picture 2> for her exact hairless head and face and <Picture 3> as a side reference for the depth of her torso and hips."
    b = "One new full-length unretouched studio photograph of <Subject 1> standing in a symmetrical A pose facing the camera directly. Perfectly frontal, with both palms, knees and toes facing the lens."
    t = say(
        a,
        b,
        stance,
        EXACT,
        "Keep her neutral closed mouth, eye shape, fine lines, natural freckles, smooth bare scalp, visible ears, bare brow ridges and bare eyelid margins from <Picture 2>.",
        ADHESIVE if stick else COVER,
        LENS,
        STUDIO,
    )
    return edit(key, t, [body, face, profile], size, seed)


def wardrobe(key, source, *, stick=True, size=SIZE, seed=12346):
    t = say(
        "In <Picture 1> edit only the opaque blue swimsuit of the adult model. The same adult model remains in a two piece swimsuit.",
        ADHESIVE if stick else COVER,
        "Everything else is identical. Exact same outline, build, size, stance, body contours, hands, fingers, feet, hairless head, skin, freckles, lighting and framing. Same natural curves, same camera.",
    )
    return edit(key, t, [source], size, seed)


def rotate(
    key,
    view,
    start,
    *,
    second=None,
    role=None,
    face=None,
    stick=True,
    size=SIZE,
    seed=12346,
    extra="",
):
    if view not in VIEWS[1:]:
        raise ValueError(view)
    sources = [start]
    a = "The 36-year-old woman in <Picture 1> is <Subject 1>. Take a single full-length studio photograph of <Subject 1> in this exact fixed A pose from a new camera."
    b = ""
    if second:
        sources.append(second)
        if role == "volume":
            b = "<Picture 2> is a reference for chest, waist and hip depth only. Preserve the exact proportions in side view. Use the stance, head, skin and swimsuit from <Picture 1>."
        elif role == "arc":
            b = "<Picture 2> shows her at the other end of the camera arc. Photograph her exactly halfway between the two cameras."
        elif role == "guide":
            b = "Use <Picture 2> for camera orientation, limb angles and framing only. Match that lens angle precisely. Use the body shape, facial features, skin colour and blue swimsuit in <Picture 1>."
        else:
            raise ValueError("Assign reference role")
    if face:
        sources.append(face)
        b = say(
            b, f"Use <Picture {len(sources)}> for her precise face shape and detail."
        )
    lens = (
        "A long telephoto lens. Her entire body stays sharp and completely in frame."
        if view in ("high", "low")
        else LENS
    )
    t = say(
        a,
        camera(view),
        b,
        "The elbows remain straight and the fingers apart. The head, arms, shoulders, hips, hands and feet stay fixed relative to each other.",
        SAME,
        EXACT,
        extra,
        KEEP if stick else REGULAR,
        lens,
        STUDIO,
    )
    return edit(key, t, sources, size, seed)
