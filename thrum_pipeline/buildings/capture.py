"""Opt-in design exploration. Never called by the offline compiler."""

import argparse
import json
from pathlib import Path

from ..capture.nano_banana import generate_nano_banana_image
from ..receipts import sha256_file

BRIEF = """Original architectural concept for a late Victorian tidal pump house converted to a coastal artist's studio.
A detached single-storey rectangular hall 7 metres wide by 11 deep, eaves 4 metres high.
Short FRONT gable has one tall deep petrol green double plank door centered between two slender arched factory windows, small circular iron oculus above. Long RIGHT side has four evenly spaced tall arched factory windows.
Dark iron multi-pane glazing with semicircular fanlights, radial brick arches, pale stone keys and sills.
Weathered burnt orange English red brick masonry, projecting brick piers, pale stone plinth, dark slate pitched gable roof, exposed cream timber verge, cast iron rainwater pipes. One square brick chimney towards rear.
Beautiful utilitarian proportions, tactile fine construction details, restrained patina. No text, signs, people, furniture outside, vegetation or other buildings."""
VIEWS = {
    "concept": "Photorealistic architectural photograph, front right three quarter street perspective in raking morning sunshine. Whole building isolated on pale warm grey ground and background with margin.",
    "elevations": "Precise orthographic modelling turnaround of the SAME building. 2x2 grid of four isolated photoreal elevations on pure white. Upper left FRONT, upper right RIGHT side, lower left REAR gable, lower right LEFT side. Straight on parallel projection, no depth visible, diffuse neutral light. Equal scale, clear margins. No labels.",
    "inside": "One wide-angle editorial photograph from just inside the entrance looking toward rear of this same converted studio. Exposed timber king post roof trusses, brick reveals and window seats, reclaimed plank floor, light through arched glazing. Show a worktable, drafting tools and shelves. No people.",
}


BRIEFS = {
    "exchange": """Original design for a country telephone exchange. Single-storey hall,
red-orange Victorian brick walls with a stone plinth and minimal brick piers,
dark grey slate gabled roof, cream verge boards, one chimney at rear ridge.
The FRONT is a short 7 metre wide gable wall with a single central 2 metre wide dark green
double door, its shallow arched head at 3.1 metres, a low stone step, and two narrow tall
arched iron factory windows, one on each side. Plain blank gable above.
BOTH long elevations are 9 metres long with THREE evenly spaced matching arched windows each.
The REAR gable has two arched windows with a wide brick wall between. No back door.
Semicircular window heads, thin black metal divisions and dark glazing. 4.3 metre eaves.
No text or neighbouring objects. No people, vegetation, labels or ground shadows.""",
    "tidehall": BRIEF,
    "boatyard": """Original design for a simple Scandinavian boatbuilder's workshop. One detached
rectangular timber shed 8 metres wide, 14 metres long, 4 metre eaves. Tall gable roof of
dark charcoal standing seam metal. Vertical Swedish oxblood red board and batten siding,
white painted corner boards, white simple fascia and substantial white door and window casings.
On the FRONT short gable end a pair of tall dark blue double plank doors in one rectangular opening,
a tall slender rectangular multi-pane factory window on each side. The two LONG sides have
five identical evenly spaced tall rectangular multi-pane factory windows each, dark glass.
The REAR short gable end has three similar windows, no door. No attic windows.
Plain utilitarian building, no porch, no chimney, no signs, no people, no text, no vegetation.
Believable coastal patina, beautiful understated proportions, simple concrete base.""",
}


def capture(directory, views, online=False, subject="tidehall"):
    if subject != "tidehall" and "inside" in views:
        raise ValueError("The interior prompt is specific to the pump house")
    sheet_only = subject == "exchange"
    if sheet_only and list(views) != ["elevations"]:
        raise ValueError("The blind exchange test takes one unconditioned sheet")
    for view in dict.fromkeys(views if sheet_only else ["concept", *views]):
        path = directory / f"{view}.png"
        refs = [] if sheet_only or view == "concept" else [directory / "concept.png"]
        prompt = BRIEFS[subject] + "\n" + VIEWS[view]
        receipt = path.with_suffix(".json")
        if path.exists() or receipt.exists():
            rec = json.loads(receipt.read_text())
            if (
                rec["sha256"] != sha256_file(path)
                or rec["prompt"] != prompt
                or rec["inputs"] != {r.name: sha256_file(r) for r in refs}
            ):
                raise ValueError(f"Capture changed, use a fresh directory: {path}")
        elif not online:
            raise FileNotFoundError(
                f"Missing {path}. Explicit --online required for generation."
            )
        generate_nano_banana_image(
            path, prompt, subject_id=subject, ref_images=refs, aspect_ratio="3:2"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("views", nargs="+", choices=list(VIEWS))
    parser.add_argument("--online", action="store_true", help="Allow paid cache misses")
    parser.add_argument("--subject", choices=BRIEFS, default="tidehall")
    args = parser.parse_args()
    capture(args.directory, args.views, args.online, args.subject)
