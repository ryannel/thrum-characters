"""Plan the Orla ten-view colour trial from the signed full-length design."""

import argparse
import json

import capture
import designs

SUBJECT = "orla"
ROLE = "signed-ten"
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


def plan():
    design, image = designs.approved(SUBJECT)
    return dict(
        subject=SUBJECT,
        role=ROLE,
        model=capture.MODEL,
        config=dict(
            type="image", mime_type="image/png", image_size="8K", aspect_ratio="3:2"
        ),
        thinking="high",
        prompt=PROMPT,
        parent=design["sha256"],
        input=design["sha256"],
        calls=1,
        retries=0,
        forecastUSD=0.50,
        attempt="first",
    ), image


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--submit", metavar="PIN")
    args = cli.parse_args()
    data, image = plan()
    pin = capture.digest(json.dumps(data, sort_keys=True).encode())
    slot = capture.BANK / "inputs" / SUBJECT / ROLE / "first"
    if args.submit is None:
        print(json.dumps(dict(data, pin=pin, exists=slot.exists()), indent=2))
    elif args.submit != pin or slot.exists():
        cli.error("Plan changed or already attempted")
    else:
        capture.send(slot, data, image)
