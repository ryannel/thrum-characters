"""Paid observations are explicitly opt-in. The city builder never calls this module."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from ...receipts import atomic_write_json, sha256_file

BRIEF = """Original production architectural reference for a 19th-century English coastal market street.
One continuous terrace of SIX distinct narrow adjoining buildings in order. Entire row, roof peaks to pavement, only one side of the street.
Each has one traditional glazed painted shop at pavement level and TWO or THREE full residential storeys ABOVE the shop.
Two or three regularly spaced tall dark sash windows with slim cream painted frames on EACH upper storey.
1 a three-storey warm ochre stucco house above an olive grocer, 2 four-storey weathered brown brick above a burgundy draper,
3 four-storey red brick above a dark petrol-teal independent bookshop with a separate residential entrance, 
4 three-storey pale sage render above a navy bakery, 5 a four-storey honey-coloured masonry house above an aubergine shop,
6 a three-storey salmon plaster house above a deep green tea shop.
Individual cornices, chimneys, varied slate pitched roofs, traditional timber shopfronts with gold lettering and brass fixtures.
No public brands or logos. No people, vehicles, trees, street furniture, no obstructions."""
VIEWS = {
    "row": """A single perfectly straight-on flat orthographic front elevation, photorealistic detailed daylight materials.
Neutral soft light, isolated on white. Keep row continuous, no gaps. No side walls or perspective.
Leave only 4 percent blank margin at each end and show the whole block. No annotations.""",
    "street": """Street-level architectural photograph of the SAME terrace from a diagonal angle looking along it
from the right, with the green tea shop nearest. Raking late afternoon light. Same order and windows. Wide view showing the whole street.""",
    "unseen": """Another terrace in this town on a different street. Vary pastels, masonry colours and shop paint.
Single front-facing rectified architectural photograph, all six buildings fully visible, against white with small margin on each side.
Soft daylight and believable detailed materials. No labels.""",
}

TRANSFER = """Create a single architectural survey photograph of a different English high street, perfectly rectified and front facing.
Show one short, continuous terrace of exactly FIVE attached late Victorian buildings from pavement to chimneys against white.
All five have a tall painted dark wood shop on the ground floor. Each shop is about 7 metres wide.
Above each shop are TWO or THREE full residential storeys with two or three regularly spaced slender Georgian sash windows per floor.
From left to right, a narrow bookbinder under red brick, sage plaster over a coffee merchant, a taller cream house over a bakery,
a grey-brown brick draper, and pale stone above a greengrocer. Gold lettering, distinct doors, no brands.
Use believable weathered materials, cold overcast light, some reflections and different curtains.
No people, vehicles, trees, power lines or street furniture. Fill the image width. Leave small white margins at both ends.
Show every window. One single flat orthographic front photograph. No side walls or perspective, no captions or scale markings."""
VIEWS["transfer"] = TRANSFER


def capture(directory, views, online=False):
    from ...capture.nano_banana import generate_nano_banana_image

    for name in dict.fromkeys(views):
        dest = directory / f"{name}.png"
        receipt = dest.with_suffix(".json")
        refs = [directory / "row.png"] if name == "street" else []
        prompt = TRANSFER if name == "transfer" else BRIEF + "\n" + VIEWS[name]
        if dest.exists() or receipt.exists():
            rec = json.loads(receipt.read_text())
            if (
                rec["sha256"] != sha256_file(dest)
                or rec["prompt"] != prompt
                or rec["inputs"] != {r.name: sha256_file(r) for r in refs}
            ):
                raise ValueError(f"Stale {name} capture, use a fresh directory")
            continue
        if not online:
            raise FileNotFoundError(f"{dest} missing. Paid capture requires --online")
        t = perf_counter()
        generate_nano_banana_image(
            dest,
            prompt,
            subject_id="marketrow",
            ref_images=refs,
            aspect_ratio="21:9",
            image_size="2K",
        )
        atomic_write_json(
            directory / f"{name}.time.json", dict(seconds=perf_counter() - t)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("views", nargs="+", choices=list(VIEWS))
    p.add_argument("--online", action="store_true")
    capture(**vars(p.parse_args()))
