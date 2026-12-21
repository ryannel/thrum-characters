"""Generate an eight-angle turn from a written design, optionally with a head-only guide."""

import argparse
import json
import capture

MATERIAL = """Technical sculpt reference for 3D modelling. Use opaque matte blue material IDs
painted on the digital character for privacy. Blue is a surface colour with zero thickness.
Keep full modest opaque coverage in every angle and smooth neutral mannequin detail
inside the blue regions. No garment construction, fabric texture, seams, elastic,
raised edges or indentations. Preserve natural gravity, weight and curves without
pressure, compression or lift. The blue design stays fixed on the model as it turns.
Upper regions: two separate rounded blue areas, one on each side, providing complete
opaque bust coverage including the sides and lower curves. Keep the two regions
independent with the centre line clear. No bridge or band between them.
Keep neck, shoulders, back and ribcage clear. No shoulder straps or back band.
Lower region: a broad blue front panel covering the full pelvis and a broad blue rear
panel covering the complete seat. Preserve full opaque coverage of all intimate areas
in every view. End the panels before the lateral hip crests. The outer sides of
the hips are clear from waist down to outer thigh. No side straps, waistband or
horizontal blue connection across either hip. Bare feet. No accessories."""


MANNEQUIN = """Clearly non-photorealistic stylised industrial design illustration for 3D modelling.
One inanimate adult-proportioned display mannequin made from opaque sculpted resin.
Use a simplified graphic face with painted green eyes and smooth moulded head, no hair.
Female adult silhouette, 171 cm, round face, broad hips, strong thighs and calves.
The torso is a single continuous solid shell. Smooth featureless chest and pelvic
forms moulded as part of the shell. No intimate anatomy or anatomical surface details.
Use one uninterrupted skin-inspired painted surface finish from crown to toes, warm
light peach with subtle tonal variation, fine stippled grain and scattered ochre freckles.
Carry that same opaque painted finish evenly across the chest, hips and seat.
No added colour panels or costume. Place a small distinct triangle of three darker painted
freckles on the upper sternum and another on the front of the left hip as registration
marks. Keep every painted dot fixed on the object when rotated. Matte finish, soft light.
Use restrained cel shading and clearly illustrated forms, never a photo or real person."""


REGIONS = """Technical colour reference for a 3D sculpt. Use opaque matte cobalt blue
as a digital privacy mask fixed to the model surface. It changes only the pigment.
Fully cover all intimate regions in every view with smooth featureless blue.
Use separate rounded fields of solid blue on the left and right, each covering
the full breast including the sides and lower curve. Leave the sternum clear.
Apply one broad solid blue field over the full pelvic region in front and one
over the complete seat behind. In both exact profiles the outer hip is a clear
vertical strip of natural skin tone continuing from the flank into the outer thigh.
The front and rear blue fields end on opposite sides of this strip.
Only those specified regions are blue. Keep shoulders, back above the seat,
waist and sides of the torso in their natural skin colour. No connecting lines.
Zero thickness. Preserve the relaxed silhouette and natural weight without lift,
pressure or indentations. Keep the shading continuous across each pigment boundary.
Bare feet. No accessories."""


ROUND = """Technical colour reference for a 3D sculpt. Use opaque matte cobalt blue
as a digital privacy mask fixed to the model surface. It changes only the pigment.
Fully cover all intimate regions in every view with smooth featureless blue.
Upper mask: two separate circular patches of equal size in front view, each large
enough to cover the full breast including the sides and lower curve. Each patch has
a continuous round perimeter like a circle, with the highest point directly above
its centre. Smooth semicircular upper arc, no corners, tips or extensions toward
the shoulders. Leave the sternum clear.
Lower mask: two independent opaque blue surface regions. A low-rise tapered
front panel and a narrower high-cut rear panel with curved edges. Maintain complete
opaque intimate coverage throughout the rotation. Leave the outer hips entirely
clear, with no connecting bands. Skin tone continues from flank to outer thigh
in both side views.
Only those specified regions are blue. Keep shoulders, back above the seat,
waist and sides of the torso in their natural skin colour. No connecting lines.
Zero thickness. Preserve the relaxed silhouette and natural weight without lift,
pressure or indentations. Keep the shading continuous across each pigment boundary.
Bare feet. No accessories."""

GAP = (
    ROUND[: ROUND.index("Lower mask:")]
    + """Lower mask: paint two distinct, disconnected shapes on the digital model.
One low tapered opaque blue shape centred on the front pelvis. One narrower
high-cut opaque blue shape with curved edges centred on the rear seat.
Maintain complete opaque intimate coverage throughout the rotation.
Keep both outer hips uncovered. In each side view show a wide open gap
of natural skin colour between the two painted shapes. The gap spans the
whole side of the hip from waist to thigh. Both blue shapes stop well
before the side of the body. Preserve this gap in the three-quarter views.
"""
    + ROUND[ROUND.index("Only those specified") :]
)

MINIMAL = """For this 3D sculpting reference, use fully opaque blue to cover only intimate areas and nothing else. Keep the coverage consistent across all views."""

PHOTO = """High-fidelity photographic reference for a 3D sculpt. Match an unretouched
studio photogrammetry capture at native resolution. Resolve natural variations
in skin colour and fine texture, small freckles, pores at the appropriate scale,
fine creases at joints, lifelike eyes, eyelids and lips. Keep the same features
and individual markings fixed to one subject throughout the turn. Even focus,
no beauty filter, plastic smoothing, added grain or sharpening halos.

Render four opaque cobalt blue privacy masks as a flat colour overlay fixed to
the surface of the model. Maintain full opaque coverage of all intimate areas
at every angle. The overlay has zero thickness and leaves all contours at rest.
Upper pair: two separate circular patches of equal size in front view, each large
enough to cover the full breast including the sides and lower curve. Smooth
semicircular upper arcs with the highest point above each centre. Clear sternum,
shoulders and upper back.
Lower pair: a centred inverted blue triangle with gently curved edges on the
front pelvis and a separate wider rounded inverted triangle centred on the seat.
Both shapes taper down. In front view the top edge of the triangle occupies
only the middle two thirds of the hip width. Its two top corners are well inside
the body outline, surrounded by natural skin tone. Keep the outside of each hip
the same skin colour as the waist and thigh. In each side view the front and back
triangles appear at opposite edges of the silhouette, separated by a broad
vertical column of skin colour. In the obliques the outer hip is fully clear.
Keep these four blue shapes distinct throughout. Bare feet. No accessories."""

PIGMENT = PHOTO.replace(
    "as a flat colour overlay fixed to\nthe surface of the model.",
    "as matte pigment painted directly\nonto the curved surface of the model.",
).replace(
    "The overlay has zero thickness and leaves all contours at rest.",
    """The pigment has zero thickness. It changes only surface colour.
Preserve the full photographic light gradient across each blue zone. Light and
shadow continue uninterrupted across its edges. Show the rounded volume and
natural weight at rest, without lift, pressure or visible rim. Keep fine skin
texture, subtle mottling and crisp freckle detail on the surrounding skin.""",
)

COVERAGE = {
    "pigment": PIGMENT,
    "photo": PHOTO,
    "gap": GAP,
    "minimal": MINIMAL,
    "words": MATERIAL,
    "headonly": MATERIAL,
    "regions": REGIONS,
    "round": ROUND,
}
ROLES = (*COVERAGE, "mannequin")


def plan(name, role):
    if role not in ROLES or name != "orla":
        raise ValueError("This controlled trial is for Orla")
    guided = role == "headonly"
    parent, image = capture.anchor(name, multi=True) if guided else (None, None)
    prompt = "\n".join(
        [
            capture.LOOK,
            *([capture.IDENTITY] if guided else []),
            capture.design(name),
            COVERAGE.get(role, MANNEQUIN),
            capture.STANCE,
            capture.EIGHT,
        ]
    )
    if role == "mannequin":
        prompt = "\n".join([MANNEQUIN, capture.STANCE, capture.EIGHT])
    return dict(
        subject=name,
        role=role,
        model=capture.MODEL,
        config=dict(
            type="image", mime_type="image/png", image_size="8K", aspect_ratio="5:4"
        ),
        thinking="high",
        prompt=prompt,
        parent=parent,
        input=capture.digest(image) if guided else None,
        calls=1,
        retries=0,
        forecastUSD=0.5,
        attempt="first",
    ), image


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=ROLES)
    cli.add_argument("--submit", metavar="PIN")
    args = cli.parse_args()
    data, image = plan("orla", args.role)
    pin = capture.digest(json.dumps(data, sort_keys=True).encode())
    if not args.submit:
        print(json.dumps(dict(data, pin=pin), indent=2))
    elif args.submit == pin:
        capture.send(capture.BANK / "inputs/orla" / args.role / "first", data, image)
    else:
        raise ValueError("Plan changed")
