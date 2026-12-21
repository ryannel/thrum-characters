"""Camera-specific H3 briefs. Pure text preview, no model imports or requests."""
import argparse

LEVEL={
    "front":"A straight front view, with both palms, knees and toes facing the lens.",
    "left45":"A front three-quarter view. Her nose, knees and toes point diagonally towards image left.",
    "right45":"A front three-quarter view. Her nose, knees and toes point diagonally towards image right.",
    "left":"A strict profile facing image left, with one eye, one ear and the near limbs in profile.",
    "right":"A strict profile facing image right, with one eye, one ear and the near limbs in profile.",
    "left135":"A rear three-quarter view. Her back, one ear and both heels are visible as she faces away towards image left.",
    "right135":"A rear three-quarter view. Her back, one ear and both heels are visible as she faces away towards image right.",
    "rear":"An exact rear view. Both ears, shoulder blades, backs of the hands and heels are visible.",
}
TILT={
    "high":"A front three-quarter view facing image left, seen from 35 degrees above. The crown, tops of the shoulders and insteps are visible.",
    "low":"From 35 degrees below, looking up from a rear three-quarter angle. Both soles are visible against continuous light grey, with the toes pointing away towards image right.",
}
BACK="Opaque cobalt pigment covers a compact area low on the gluteal midline, tapering down towards the perineum."
EDGE="Its edges fade softly into the surrounding skin."


def coverage(view):
    if view in {"rear","left135","right135"}:
        return BACK+" "+EDGE
    if view=="low":
        return "A single opaque cobalt patch covers the perineum and centre of the buttocks. "+EDGE
    if view in {"left","right"}:
        return ("Opaque cobalt pigment covers the visible areola and nipple, with curved edges of the "
                "pelvic marking visible in profile. The pigment follows the contours of the skin.")
    if view in {"front","left45","right45","high"}:
        return ("Round patches of opaque cobalt pigment cover the nipples and areolae. A compact "
                "patch of the same pigment covers the pubic region. The edges fade softly into the surrounding skin.")
    raise ValueError("Unknown camera")


def brief(view):
    camera=LEVEL[view]+" The lens is level at waist height." if view in LEVEL else TILT[view]
    return " ".join((
        "The adult athlete in <Picture 1> is <Subject 1>.",
        "The target image is a single full-length photograph of <Subject 1>.",
        camera,
        "Preserve her proportions, bald scalp, freckles and relaxed A pose.",
        coverage(view),
        "Soft, even diffuse light, matte skin and a plain light grey background. "
        "The complete figure is in sharp focus with a small margin around it.",
    ))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("view",choices=[*LEVEL,*TILT,"all"])
    arg=cli.parse_args().view
    for name in [*LEVEL,*TILT] if arg=="all" else [arg]:
        print(name,brief(name),sep="\n")
