"""One controlled change to opaque-v1, in its own archive. No network by default."""

import argparse
import json
from pathlib import Path
import sys

import capture
import generate
import recipe

HERE = Path(__file__).resolve().parent
PRIMARY = capture.ROOT / ".cache/references82"
STORE = PRIMARY / "swimmer-v2"
VERSION = "swimmer-v2"
DEVELOPMENT = ("arun", "ivar")
TRANSFER = ("lev",)
MEN = DEVELOPMENT + TRANSFER
BRIEFS = """Technical 3D scan of an adult male swimmer wearing standard men's matte blue
swim briefs. Shirtless with chest, shoulders and back uncovered. Bare feet. Classic men's
swim briefs with a low curved waist and solid side panels, fully opaque coverage of the
pelvis and seat. Keep the hip bones and upper thighs visible. Treat the briefs as a flat
blue material ID with smooth shading and neutral mannequin detail inside the blue area.
No raised edges, seams, elastic pressure or other accessories. Preserve the natural weight
of the torso at rest. Hold the same coverage constant through the rotation."""


def configure(name):
    if name not in MEN or capture.read_design(name)["frame"] != "male":
        raise ValueError("This revision only applies to the adult male designs")
    capture.design(name)  # includes the age check
    capture.BANK = STORE
    # In this process all body requests use the same alternate wardrobe. Children,
    # guide generation, camera constraints and all evaluation code remain frozen.
    capture.CONTOUR = BRIEFS
    recipe.VERSION = generate.VERSION = VERSION


def plan(name, single=False):
    configure(name)
    work = generate.plan(name)
    action = "body" if single else "generate"
    available = int(work["slots"][recipe.BODY]["state"] == "new")
    return dict(
        work,
        mode=action,
        calls=available if single else work["remainingCalls"],
        usd=available * recipe.BUDGET[recipe.BODY] if single else work["forecastUSD"],
        selection=generate.hashed([action, work["pin"], capture.sha(Path(__file__))]),
    )


def submit(name, single, pin):
    work = plan(name, single)
    if pin != work["selection"]:
        raise ValueError("Selection changed. Recheck the plan.")
    if not work["calls"]:
        raise ValueError("No unused slots")
    guard = PRIMARY / "limit-to"
    if guard.exists() and guard.read_text().strip() != name:
        raise ValueError("Subject paused")
    if name in TRANSFER:
        from swimmer_freeze import verify_transfer

        verify_transfer()
    if not single:
        return generate.generate(name, work["pin"])
    data, image = generate.planned(name, recipe.BODY)
    if generate.hashed(data) != work["slots"][recipe.BODY]["request"]:
        raise ValueError("Guide changed")
    capture.send(generate.slot(name, recipe.BODY), data, image)
    return generate.status(name, recipe.BODY, data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=MEN)
    cli.add_argument("--body-only", action="store_true")
    cli.add_argument("--submit", metavar="SELECTION")
    args = cli.parse_args()
    try:
        if args.submit:
            value = submit(args.name, args.body_only, args.submit)
        else:
            value = plan(args.name, args.body_only)
        print(json.dumps(value, indent=2))
    except (OSError, ValueError, RuntimeError) as err:
        sys.exit(str(err))
