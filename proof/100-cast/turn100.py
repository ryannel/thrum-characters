"""Camera-specific H3 still edits on original subject studies. Planning only."""

from h3_brief import LEVEL, TILT
from edit import edit, BUILD, POSE, FEATURES, STUDIO

COVER = "She wears a sleek opaque cobalt-blue two-piece swimsuit. The unpadded plunge swim top has two separate full cups connected by a narrow bridge, a deep V neckline and slender straps. Both breasts are fully covered. Matching high-leg bikini briefs with slim sides sit high on the hip, with full front and back coverage. Thin smooth solid fabric follows her curves without compressing her figure."
SECOND = "Her new swimsuit is solid opaque cobalt blue. A simple strapless bandeau sports swim top fully covers her bust with straight level edges and no shoulder straps. Matching low-slung square-cut swim shorts reach a few centimetres down each thigh, below the crease of the hip. The fabric is unpadded, thin, seamless, matte and soft. It fits very closely without compressing her figure."
SIZE = (3072, 4608)
LARGE = (4096, 6144)
FULL = (5632, 8448)
ANGLE = LEVEL | TILT
SAME = "Keep her exact adult build, proportions and skin colour, her bare scalp, bare brow ridges, bare eyelid margins and freckles. Her mouth stays gently closed."
LENS = "A level, distant telephoto lens at waist height. Entire figure in sharp focus with a little space above her head and below both feet."
BACK = {"left135", "right135", "rear", "low"}


def say(*clauses):
    return " ".join(x for x in clauses if x)


def stand(k, body, face, shape=None, *, size=SIZE, seed=12346, extra=""):
    a = "The 36-year-old woman in <Picture 1> is <Subject 1>. Use <Picture 1> for the body, including every proportion, and <Picture 2> for the exact face and hairless head of <Subject 1>."
    b = (
        "The same woman's other angle in <Picture 3> specifies her chest and hip volume only. Keep the body from <Picture 1>."
        if shape
        else ""
    )
    prompt = say(
        a,
        b,
        "Make a single straight-on, full-length studio photograph of <Subject 1> standing in a symmetrical A-pose.",
        LEVEL["front"],
        POSE,
        BUILD,
        extra,
        "Keep her neutral closed mouth, eye shape, fine lines, smooth bare scalp, visible ears, bare brow ridges and bare eyelid margins from <Picture 2>.",
        COVER,
        LENS,
        STUDIO,
    )
    return edit(k, prompt, [body, face] + ([shape] if shape else []), size, seed)


def cover_swap(key, source, *, size=None, seed=12345):
    from cache100 import verify

    size = size or tuple(verify(source)["size"])
    prompt = say(
        "In <Picture 1> change only the swimsuit of the adult woman. She remains in a two-piece swimsuit throughout.",
        SECOND,
        "Make an exact in-place wardrobe edit. Keep her stance, hands and feet, all proportions, body contours, hairless head, skin texture, freckles, lighting, background, scale and framing identical down to the pixel. Change no other detail.",
    )
    return edit(key, prompt, [source], size, seed)


def camera(view):
    if view == "front":
        return LEVEL[view]
    if view == "rear":
        return (
            "Rotate her entire body exactly 180 degrees as a single rigid figure. "
            + LEVEL[view]
            + " Her nose is hidden."
        )
    if view in TILT:
        return TILT[view]
    side = "left" if view.startswith("left") else "right"
    other = "right" if side == "left" else "left"
    if view.endswith("135"):
        return f"Take a rear three-quarter photograph from exactly halfway between the rear and the side. The entire body faces diagonally away to image {side}. The near shoulder partly hides the far shoulder. Show equal amounts of her back and near flank. Both heels and one ear are visible."
    if view.endswith("45"):
        return f"Rotate her entire body through 45 degrees towards image {side} as a single rigid figure. The camera is exactly halfway from a straight front view to a strict profile. The nose, sternum, knees and toes all face diagonally towards the {side} edge. The far shoulder is foreshortened."
    if view not in ("left", "right"):
        raise ValueError(view)
    return f"Rotate her entire body as one rigid figure 90 degrees towards image {side}. A strict side profile. The tip of her nose and the toes point towards the {side} edge. The back of her head and both heels point towards the {other}. One eye and one ear are visible. The near wrist hides the far wrist and the near ankle hides the far ankle."


def orbit(
    k, view, start, aux=None, face=None, *, size=SIZE, seed=12346, role=None, extra=""
):
    sources = [start]
    a = "The adult woman in <Picture 1> is <Subject 1>. Make a single new full-length photograph of <Subject 1> in this exact fixed A-pose from a different camera."
    b = ""
    if aux:
        sources.append(aux)
        if role == "volume":
            b = "<Picture 2> is a fitting reference for the size and depth of her bust, waist and hips only. Use the full projection of the bust and buttocks in <Picture 2>. Keep her stance, head, skin, swimsuit and proportions from <Picture 1>."
        elif role == "angle":
            b = "<Picture 2> shows the same woman from the other end of the camera arc. Photograph her precisely halfway between the two cameras."
        elif role == "guide":
            b = "<Picture 2> illustrates the camera position, framing and pose only. Copy the camera angle exactly. Use only the subject, proportions, identifying marks, skin and blue swimsuit in <Picture 1>."
        else:
            raise ValueError("Assign the second photo")
    if face:
        sources.append(face)
        b = say(
            b,
            f"Use <Picture {len(sources)}> for the precise shape and detail of her face.",
        )
    lens = (
        "A distant telephoto lens. Her whole body stays sharp and completely in frame against seamless grey."
        if view in TILT
        else LENS
    )
    t = say(
        a,
        camera(view),
        b,
        "The elbows remain straight and the fingers apart. The head, arms, shoulders, hips, hands and feet stay fixed relative to each other.",
        SAME,
        extra,
        "She still wears exactly the same opaque cobalt-blue two-piece swimsuit with full cups, slim straps and high-leg full briefs.",
        lens,
        STUDIO,
    )
    return edit(k, t, sources, size, seed)


def face_turn(k, src, view, *, guide=None, size=(2048, 2560), seed=12345, extra=""):
    if view not in ("left", "right", "left45", "right45", "high", "low"):
        raise ValueError(view)
    side = "left" if view.startswith("left") else "right"
    other = "right" if side == "left" else "left"
    if view in TILT:
        direction = {
            "high": "Look down at her from 25 degrees above eye level. Show the crown of the skull, brows and top planes of the nose.",
            "low": "Look up at her from 25 degrees below eye level showing both nostrils, the underside of the chin and the jaw.",
        }[view]
    elif view.endswith("45"):
        direction = f"A three-quarter portrait, 45 degrees towards image {side}, exactly halfway from the front to a true profile. The far cheek is foreshortened."
    else:
        direction = f"A strict 90-degree profile portrait facing image {side}. The tip of her nose points at the {side} edge of the frame and the back of her skull towards the {other}. Only one eye, one nostril and one ear are visible. The far eye is completely hidden."
    guide_text = (
        "<Picture 2> is a supplementary reference for the nose and jawline only. Keep the hairless head in <Picture 1>."
        if guide
        else ""
    )
    t = say(
        "The adult woman in <Picture 1> is <Subject 1>. Make a portrait photograph of <Subject 1> from a new camera.",
        direction,
        guide_text,
        "Her head and shoulders rotate together. She keeps looking straight ahead in the direction she faces at eye level. Her lips remain closed, expression neutral.",
        FEATURES,
        SAME,
        extra,
        "The entire hairless head from crown to neck fits in the frame with a narrow margin. Keep her blue swimsuit. Long portrait lens.",
        STUDIO,
    )
    return edit(k, t, [src] + ([guide] if guide else []), size, seed)
