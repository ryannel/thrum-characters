"""Historical turnaround experiment from the first approved front only."""

import argparse
import json

import capture
import designs

SUBJECT = "orla"
ROLE = "signed-ten"
FRONT = designs.HERE / "signed-front.json"
PROMPT = """Create one photographic full-body turnaround sheet for 3D character modelling.
The attached full-length photograph is the single source of truth for this fictional
adult woman. Reproduce this specific person ten times from different cameras.
First match her face in the front panel. Preserve her facial proportions, green eyes,
eyelid shapes, nose, cheeks, chin, lip contour, subtle closed-mouth expression,
skin tone and distinctive scatter of freckles. Retain the same head size relative
to her shoulders, neck, body weight, natural waist, hip width, upper arms, thighs,
knees and calves. No slimming, reshaping, beautification or age change.

Use a completely hairless scan base with smooth bald scalp and no brows, lashes or
body hair. Replace the outfit with opaque matte cobalt-blue seamless scan coverings.
Two separate round upper covers fully cover the breasts. A tapered front pelvic panel
and wider rounded rear panel cover the groin and seat, leaving the outer hips clear.
Maintain full opaque modesty coverage from every angle. Flush, without lift, pressure,
straps, seams or raised edges. Preserve continuous natural shading across the blue
surfaces. Bare feet. No accessories.

Freeze a single relaxed symmetrical low A-pose. Head level, arms 25 degrees from the
torso, straight elbows, open palms facing forward, thumbs out, fingers slightly spread,
hands clear of thighs. Feet parallel, hip-width apart. Keep wrists, gaze, head and
feet fixed relative to the body. Move only the camera.

Exactly TEN uncropped full-length views in a precise grid of FIVE equal columns by
TWO equal rows. Read each row left to right. The first eight cameras are level at
mid-height, rotating by 45 degrees between views, orthographic projection.
Top row: front, front three-quarter facing image left, exact left-facing profile,
rear three-quarter toward image left, direct back.
Bottom row: rear three-quarter toward image right, exact right-facing profile,
front three-quarter facing image right, elevated front three-quarter camera looking
DOWN 35 degrees, low rear three-quarter camera looking UP 35 degrees. In the last two
cells keep the entire standing figure at the same camera scale, naturally foreshortened.
Centre each figure in its cell. Level views fill 90 percent of cell height with
crowns and soles aligned. Clear white space around every head, fingertip and toe.
Pure white background, no ground shadows, grid lines, captions or other graphics.
Soft even diffuse studio daylight, consistent exposure, sharp unretouched photographic
detail at full resolution, natural skin texture and fine joint creases in every view."""


OUTFIT = """Create a single photorealistic character turnaround sheet for a 3D modelling
design review. The attached full-length studio photograph is the approved design of
one fictional adult woman. Match it exactly in the first panel. Photograph that same
person in the same outfit from three more angles. Preserve her facial features, slight
closed-mouth smile, freckles, short wavy copper hair, hair volume and side part.

Keep the original physique and weight in all four views. Match the head-to-body ratio,
shoulder breadth, natural bust fullness and position, ribcage, soft waist, abdomen,
hips, upper arms, thighs and calves to the photograph. Retain the natural depth of her
torso in profile. No slimming, exaggeration, reshaping or retouching. Reproduce the
same dark green ribbed tank top and charcoal drawstring shorts with light side trim,
including their original fit, neckline, hem lengths, waistband height and fabric texture.
Bare feet. Keep her relaxed stance, arms slightly out, fingers relaxed, head and gaze
aligned with torso. Freeze the pose and rotate the entire person as one unit.

Exactly four complete head-to-toe figures in ONE horizontal row of FOUR equal width
cells. Left to right: direct FRONT matching the reference, front THREE-QUARTER turned
45 degrees toward image left, true 90 degree PROFILE facing image left, direct BACK
facing away. In profile the far foot is aligned behind the near foot. All at the same
scale, aligned crowns and soles, level camera at mid-height, long lens with minimal
perspective. Fill 92 percent of cell height, centred with clear margins on every side.
Soft diffuse daylight, consistent colour and exposure, crisp natural photographic detail.
Seamless pure white background, no cast shadows, labels, borders, extra figures or text."""


def plan(outfit=False):
    design, image = designs.approved(SUBJECT, FRONT)
    return dict(
        subject=SUBJECT,
        role="signed-outfit" if outfit else ROLE,
        model=capture.MODEL,
        config=dict(
            type="image", mime_type="image/png",
            image_size="4K" if outfit else "8K",
            aspect_ratio="21:9" if outfit else "3:2",
        ),
        thinking="high",
        prompt=OUTFIT if outfit else PROMPT,
        parent=design["sha256"],
        input=design["sha256"],
        calls=1,
        retries=0,
        forecastUSD=0.17 if outfit else 0.50,
        attempt="first",
    ), image


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--outfit", action="store_true", help="Four clothed design views")
    cli.add_argument("--submit", metavar="PIN")
    args = cli.parse_args()
    data, image = plan(args.outfit)
    pin = capture.digest(json.dumps(data, sort_keys=True).encode())
    slot = capture.BANK / "inputs" / SUBJECT / data["role"] / "first"
    if args.submit is None:
        print(json.dumps(dict(data, pin=pin, exists=slot.exists()), indent=2))
    elif args.submit != pin or slot.exists():
        cli.error("Plan changed or already attempted")
    else:
        capture.send(slot, data, image)
