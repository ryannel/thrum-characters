"""Preview the current H3 briefs or list exact worker jobs. No submissions."""
import argparse
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Appearance:
    """Only carry over visible features of the selected full figure."""
    pronoun: str = "her"
    markings: str = "freckles"
    coverage: str = "upper-and-lower"
    subject: str = "athlete"

    def __post_init__(self):
        if self.pronoun not in ("her", "his", "their") or self.coverage not in ("upper-and-lower", "lower"):
            raise ValueError("Check possessive pronoun and opaque coverage")
        if self.subject not in ("person", "athlete") or self.markings not in ("freckles", "skin markings", "complexion"):
            raise ValueError("Use features visible in the approved complete source")


ORLA = Appearance()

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
INWARD="A narrow soft transition stays inside its upper and side edges."


def coverage(view, appearance=ORLA):
    if view in {"rear","left135","right135"}:
        return BACK+" "+EDGE
    if view=="low":
        return "A continuous opaque cobalt patch covers the pelvic underside and low gluteal midline. "+EDGE
    if appearance.coverage=="lower" and view in {"left","right","front","left45","right45","high"}:
        return "The compact opaque cobalt pelvic marking keeps the same shape and continuous shading. "+EDGE
    if view in {"left","right"}:
        return ("Opaque cobalt pigment covers the visible areola and nipple, with curved edges of the "
                "pelvic marking visible in profile. The pigment follows the contours of the skin.")
    if view in {"front","left45","right45","high"}:
        return ("Round patches of opaque cobalt pigment cover the nipples and areolae. A compact "
                "patch of the same pigment covers the pubic region. The edges fade softly into the surrounding skin.")
    raise ValueError("Unknown camera")


def rear_turn(view, appearance=ORLA):
    """The selected rear photograph supplies identity and the back marking."""
    if view not in ("left135","right135"):
        raise ValueError("Rear guide only for rear obliques")
    side = "left" if view=="left135" else "right"
    return " ".join((f"The adult {appearance.subject} in <Picture 1> is <Subject 1>.",
        "The target image is a new full-length photograph of <Subject 1> from a rear three-quarter "
        "camera exactly halfway between the back and the side.",
        f"Rotate the entire figure in <Picture 1> through 45 degrees towards image {side}. "
        f"The head, shoulders, hips, hands and feet turn together towards the {side} edge. "
        "The near flank is clearly visible. The near shoulder partially hides the far shoulder. "
        "One ear and both heels are visible.",
        f"Keep {appearance.pronoun} build, smooth hairless scalp, {appearance.markings} and relaxed A pose.",
        coverage(view,appearance),
        "Level waist-height lens, diffuse studio illumination, matte skin and a light grey background. "
        "Sharp focus throughout with a small margin around the whole body."))


def from_profile(view, appearance=ORLA):
    if view not in ("left135","right135"):
        raise ValueError("Choose the back diagonal matching the profile")
    side = "left" if view=="left135" else "right"
    return " ".join((f"The adult {appearance.subject} in <Picture 1> is <Subject 1>.",
        "The target is a new full-length photograph of <Subject 1> from a rear three-quarter angle. "
        "Move the camera 45 degrees around the subject from the profile in <Picture 1> towards the back. "
        "Photograph the near side and the back in equal measure.",
        f"The entire body faces diagonally away towards image {side}. The back of the head, one ear, "
        "the near shoulder blade, the near flank and both heels are visible.",
        f"Keep {appearance.pronoun} proportions, smooth hairless scalp, {appearance.markings} and relaxed A pose.",
        coverage(view,appearance),
        "Even diffuse studio light, matte skin and a seamless light grey background. "
        "Level waist-height lens. The whole figure is sharp with a small margin around it."))


def between(view, appearance=ORLA):
    """Request an intermediate camera between two existing photos of one subject."""
    if view not in ("left135","right135"):
        raise ValueError("Bracket an oblique with a profile and a back")
    side = "left" if view=="left135" else "right"
    return " ".join((
        f"<Picture 1> and <Picture 2> show the same adult {appearance.subject} in one fixed stance.",
        "The target is one full-length studio photograph taken exactly halfway between these two cameras.",
        "The camera moves 45 degrees from the side in <Picture 1> towards the back in <Picture 2>.",
        f"A rear three-quarter view. The whole figure faces diagonally away towards image {side}. "
        "The side and back are equally visible. The near ear, near flank and both heels are in view.",
        f"Preserve {appearance.pronoun} build, smooth hairless head, skin colour and {appearance.markings}. "
        "The relaxed A pose stays fixed from head to toes.",
        coverage(view,appearance),
        "Level, waist-height lens. Even diffuse light, matte skin, seamless light grey background. "
        "Sharp focus throughout with a small margin around the whole body."))


def turn(view, appearance=ORLA):
    """A single photograph and a rotation of the whole subject, including the feet."""
    if view not in LEVEL or view in {"front","rear"}:
        raise ValueError("Choose a level oblique or profile")
    side,other = ("left","right") if view.startswith("left") else ("right","left")
    if view.endswith("135"):
        angle = 135
        look = ("The camera sees the back and the near side in equal measure. "
                f"The head, shoulders, hips and feet face diagonally away towards the {side} edge. "
                "Both heels and one ear are visible. The near shoulder partially hides the far one.")
    elif view.endswith("45"):
        angle = 45
        look = (f"A front three-quarter photograph, exactly halfway between the front and the side. "
                f"The nose, sternum, knees and toes all face diagonally towards the {side} edge.")
    else:
        angle = 90
        look = (f"An exact side view. The tip of the nose and the toes point towards the {side} "
                f"edge of the photograph, the back of the head and heels towards the {other}. "
                "One eye and one ear are visible. The near wrist hides the far wrist. "
                "The near ankle hides the far ankle.")
    preserve=(f"Keep {appearance.pronoun} original proportions, muscle tone, "
              f"skin colour, {appearance.markings} and smooth hairless scalp.")
    if angle<135:
        preserve+=" Keep the same face and expression, smooth bare brow ridges and bare eyelid margins."
    return " ".join((f"The adult {appearance.subject} in <Picture 1> is <Subject 1>.",
        f"The target image is a new full-length photograph of <Subject 1> rotated as a single "
        f"rigid figure through {angle} degrees towards image {side}.",look,
        "The relaxed A pose stays fixed from head to toes.",preserve,coverage(view,appearance),
        "Level waist-height lens. Even diffuse light, matte skin and a seamless light grey background. "
        "The entire figure is in sharp focus with a small margin around it."))


def brief(view,*,inward=False,appearance=ORLA,projection=False,camera_first=False,frame=False):
    if inward and view!="rear":
        raise ValueError("The edge test is a single rear comparison")
    if view not in LEVEL and view not in TILT:
        raise ValueError("Unknown camera")
    if projection and (inward or view in {"front","rear"}):
        raise ValueError("Use the existing anchor in this camera")
    if frame and not (projection and camera_first):
        raise ValueError("Put the pinned camera diagram first")
    side="left" if view.startswith("left") else "right"
    if view.endswith("45"):
        camera=(f"A 45 degree front three-quarter view facing image {side}. The nose, shoulders, "
                f"knees and parallel feet turn together halfway between front and profile. Both eyes are visible.")
    elif view.endswith("135"):
        camera=(f"A 135 degree rear three-quarter view, halfway between profile and back. The head, "
                f"shoulders and feet face diagonally away towards image {side}. One ear and both heels are visible.")
    elif view in {"left","right"}:
        camera=(LEVEL[view]+" The near shoulder, wrist and foot line up with the far ones.")
    elif view in LEVEL:
        camera=LEVEL[view]
    else:
        camera=TILT[view]
    if view in LEVEL:
        camera+=" The lens is level at waist height."
    source=f"The adult {appearance.subject} in <Picture 1> is <Subject 1>."
    target="The target image is a single full-length photograph of <Subject 1>."
    constraint=""
    if camera_first:
        if not projection:
            raise ValueError("A camera-first edit needs its own pinned projection")
        source=("The grey projection in <Picture 1> is <Subject 1>. "
                f"The adult {appearance.subject} in <Picture 2> is <Subject 2>.")
        target=("The target image is a single head-to-toe reference photograph of <Subject 2> "
                "in the precise framing, viewpoint and pose of <Subject 1>. "
                "The projected outline and the positions of shoulders, hands and feet come from <Subject 1>. "
                "The identity, build, skin colour and fine markings come from <Subject 2>.")
        if view=="high":
            camera=("The camera looks steeply down from 35 degrees above, 45 degrees around towards image left. "
                    "See the crown, tops of the shoulders and tops of the feet. The nearer hand is much lower "
                    "in the image than the far hand.")
        if view=="low":
            camera=("The camera looks steeply up from 35 degrees below, at a rear three-quarter view. "
                    "Both soles are visible from below against continuous light grey, toes pointing away "
                    "towards image right. The nearer hand is higher in the image than the far hand.")
        if frame:
            # Use a single subject. The stock figure's proportions, arm bend
            # and stance are different from those in the approved photograph.
            source=("Use the camera angle in <Picture 1> for a head-to-toe photograph "
                    f"of the adult {appearance.subject} in <Picture 2>.")
            target=("The photograph fills the frame of <Picture 1>. Use its camera height, "
                    "direction and foreshortening. Keep the full body, stance, arm angles, "
                    "hand positions and skin of the person in <Picture 2>.")
    elif projection:
        source+=" <Picture 2> specifies the exact pose, camera and framing."
        constraint=" Match the outline and joint positions in <Picture 2> using the appearance in <Picture 1>."
    keep=f"Preserve {appearance.pronoun} proportions, bald scalp, {appearance.markings} and relaxed A pose."
    if view in {"left45","right45","high","left","right"}:
        keep+=" Keep the same face and expression, smooth bare brow ridges and bare eyelid margins."
    if view not in {"front","rear"}:
        keep+=" Keep the elbows straight, fingers separated and feet parallel."
    text=" ".join((
        source,target,
        camera+constraint, keep,
        BACK+" "+INWARD if inward else coverage(view,appearance),
        "Soft, even diffuse light, matte skin and a plain light grey background. "
        "The complete figure is in sharp focus with a small margin around it.",
    ))
    if text.count("cobalt")!=1 or re.search(r"\b(seat|turntable|platform|floor|glass|pedestal)\b",text,re.I):
        raise ValueError("Repeated coverage or unintended support")
    return text


def camera_job(view,*,inward=False):
    """Keep archived jobs immutable. Reuse an existing front and single rear."""
    if view not in LEVEL and view not in TILT:
        raise ValueError("Unknown camera")
    if inward:
        if view!="rear":
            raise ValueError("Select rear for the inside-edge comparison")
        return "capture48_rear5"
    if view=="front":
        return "blend48"
    if view=="rear":
        return "capture48_rear4"
    return "capture48_clean_"+view


def plan(names,*,inward=False):
    import json
    from h3_turn import HERE, VIEWS, ANCHOR, ANCHOR_SHA, prescribed
    book=json.loads((HERE/"h3-turns.json").read_bytes())
    if book["files"][ANCHOR]["image.png"]!=ANCHOR_SHA:
        raise ValueError("Wrong front")
    for view in names:
        name=camera_job(view,inward=inward)
        pins=book["files"].get(name,{})
        item=dict(job=name,view=view,target=list(VIEWS[view]),image=pins.get("image.png"),
                  needsImage="image.png" not in pins,needsMaps="fields.npz" not in pins)
        if name!=ANCHOR:
            spec=prescribed(name)
            if spec["prompt"]!=brief(view,inward=inward):
                raise ValueError("Preview differs from the worker")
            item.update(spec)
        yield item


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("view",choices=[*LEVEL,*TILT,"all"])
    cli.add_argument("--inward",action="store_true",help="Preview the untested, single rear edge revision")
    cli.add_argument("--plan",action="store_true",help="List proposed worker requests and already saved captures")
    args=cli.parse_args()
    if args.inward and args.view!="rear":
        cli.error("--inward is only for the rear comparison")
    names=[*LEVEL,*TILT] if args.view=="all" else [args.view]
    if args.plan:
        import json
        jobs=list(plan(names,inward=args.inward))
        print(json.dumps(dict(submitted=0,retries=0,imagesNeeded=sum(j["needsImage"] for j in jobs),
                              mapsNeeded=sum(j["needsMaps"] for j in jobs),jobs=jobs),indent=2))
    else:
        for name in names:
            print(name,brief(name,inward=args.inward),sep="\n")
