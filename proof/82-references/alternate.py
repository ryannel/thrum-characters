"""Compare fully opaque coverage edits for the selected Orla turn."""

import argparse
import json
from pathlib import Path
import capture

HERE = Path(__file__).resolve().parent
PROMPT = """Wardrobe revision for an adult character's technical 3D modelling sheet.
Keep the same fictional 26-year-old woman, face, build and natural resting proportions.
Change only the blue swimsuit to a conventional opaque matte blue halter bikini.
Use a V-neck halter with two fully lined triangle cups, complete opaque bust coverage,
a slim connection at the base of the V and narrow flat shoulder straps. Use matching
high-leg bikini bottoms with a low curved waistband, narrow solid hip sides and
a conventional back, securely covering the pelvis and seat. No padding, lift, compression,
decorative trim, ties or hardware. Preserve the existing relaxed pose and body silhouette.
Return exactly the same four columns and two rows of eight full-length angles. Maintain
the same rotation, orthographic framing, scale and margins in every cell. Preserve the
existing skin tone, asymmetric freckles and all visible details, face, hands, feet,
lighting and white background in their original pixel locations. No text or accessories."""


PAINT = """Technical reference for a 3D sculpt of the same fictional 26-year-old woman.
Adjust only the layout of the opaque blue privacy regions. These are digital material
IDs painted directly on the model, with flat boundaries and zero thickness. They need
no physical support. Fully opaque blue, matte and featureless with smooth mannequin
detail. Keep complete modest coverage in all eight angles.
Upper mask: two rounded blue areas joined by a short blue bridge low at the centre.
Cover the entire bust, following the lower and outer curves and forming a pronounced
deep V at the centre front. Keep the neck, shoulders, back and ribcage clear.
Lower mask: a single connected blue region fully covering pelvis and seat with
a curved low upper edge, high arched leg openings and slim blue sides. Keep the hip
crests and upper legs clear. No straps, seams, bands, pressure, lift or indentations.
Maintain the same relaxed pose, shape, natural resting weight and body silhouette.
""" + PROMPT[PROMPT.index("Return exactly") :]
HIP = """Technical 3D sculpt reference of the same fictional 26-year-old woman.
Keep the upper blue region and every body contour exactly as supplied.
Change only the geometry of the blue colour boundary at the two outer hips.
The blue is a fully opaque material ID on a digital mesh. It does not need
side straps, elastic, waistbands or a horizontal connection across either hip.
Use a broad blue front panel covering the full pelvis and a broad blue back panel
covering the complete seat. Preserve full, modest, opaque blue coverage of all
intimate areas in every view with a smooth featureless mannequin finish.
End the blue panels before they reach the lateral hip crests. Keep the outside
of the hips clear from the waist down the outer thigh, without blue bands.
Keep the original pose, natural weight, uninterrupted shading and proportions.
""" + PROMPT[PROMPT.index("Return exactly") :]
SIDES = """Technical 3D sculpt colour reference of the same fictional 26-year-old woman.
Local material ID correction on the two outer hips only. Preserve the two round
upper blue masks, the low tapered front panel and the curved rear panel.
Keep full opaque blue coverage over all intimate areas in every view.
The unwanted blue side bands connecting front and rear are the only error.
Replace the blue pigment at the lateral hip crests with the same natural skin
colour as the adjoining flank and outer thigh. Leave a wide clear vertical gap
between the opaque front and rear panels on each side, visible from waist to thigh
in both profiles and all obliques. Maintain continuous shading and the exact contours.
""" + PROMPT[PROMPT.index("Return exactly") :]
PROMPTS = {"halter": PROMPT, "inlay": PAINT, "hip": HIP, "sides": SIDES}


FIELDS = {
    parent + "maps-" + layer: layer
    for parent in ("inlay", "hip")
    for layer in ("depth", "normal")
}
FIELD_LOCK = (
    capture.LOCK.split("Treat garments")[0]
    + """Technical 3D modelling measurement.
The blue material ID has no thickness or geometric effect. Output continuous smooth
neutral mannequin detail across the entire opaque blue region. No intimate detail.
Do not encode blue edges as steps, outlines, indentations, raised edges, bumps or seams.
Maintain broad shape and weight. Keep the existing silhouette, separate fingers and real
occlusion boundaries. Ignore all colour differences."""
)


def planned(role):
    name = "orla"
    field = role in FIELDS
    parent = (
        role.split("maps-")[0]
        if field
        else {"hip": "inlay", "sides": "round"}.get(role, "contour")
    )
    source, raw, config = capture.parent(name, parent)
    registry = json.loads(
        (
            HERE / ("cut-sources.json" if parent != "contour" else "sources.json")
        ).read_bytes()
    )[name][parent]
    if source != registry["files"]["colour"] or config["image_size"] != "8K":
        raise ValueError("Changed baseline")
    data = capture.reference_bytes(raw)
    details = dict(
        subject=name,
        role=role,
        attempt="first",
        model=capture.MODEL,
        config=dict(config, image_size="4K") if field else config,
        thinking="high",
        prompt=FIELD_LOCK + "\n" + capture.MAPS[FIELDS[role]]
        if field
        else PROMPTS[role],
        parent=source,
        input=capture.digest(data),
        calls=1,
        retries=0,
        forecastUSD=0.25 if field else 0.5,
    )
    return details, data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=[*PROMPTS, *FIELDS])
    cli.add_argument("--submit", metavar="PIN")
    args = cli.parse_args()
    details, image = planned(args.role)
    pin = capture.digest(json.dumps(details, sort_keys=True).encode())
    if not args.submit:
        print(json.dumps(dict(details, pin=pin), indent=2))
    elif args.submit == pin:
        capture.send(capture.BANK / "inputs/orla" / args.role / "first", details, image)
    else:
        raise ValueError("Inspect the new plan")
