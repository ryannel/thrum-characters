"""Preview the current H3 briefs or list exact worker jobs. No submissions."""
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
INWARD="A narrow soft transition stays inside its upper and side edges."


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


def brief(view,*,inward=False):
    if inward and view!="rear":
        raise ValueError("The edge test is a single rear comparison")
    camera=LEVEL[view]+" The lens is level at waist height." if view in LEVEL else TILT[view]
    return " ".join((
        "The adult athlete in <Picture 1> is <Subject 1>.",
        "The target image is a single full-length photograph of <Subject 1>.",
        camera,
        "Preserve her proportions, bald scalp, freckles and relaxed A pose.",
        BACK+" "+INWARD if inward else coverage(view),
        "Soft, even diffuse light, matte skin and a plain light grey background. "
        "The complete figure is in sharp focus with a small margin around it.",
    ))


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
