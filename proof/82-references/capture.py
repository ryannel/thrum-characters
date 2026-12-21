"""Plan one observation by default. An explicit pinned submission makes exactly one request."""

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

from PIL import Image
import requests
from layouts import FIELD_PARENTS

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from banana import MODEL, secret, sha  # noqa: E402

BANK = ROOT / ".cache/references82"
DEV = ("orla", "arun", "mara", "ivar", "ren")
SUIT = """Plain matte deep navy opaque athletic two-piece training uniform. Broad strap high-neck
sports top fully covering the chest and full-coverage short swimming trunks from hips to upper thigh.
A gentle natural fit with no compression or padding. Seamless flat material, no folds, piping,
waist bands, logos or edge pressure. Bare feet. No accessories."""
POSE = """Freeze a low symmetrical A-pose. Straight elbows, arms angled 25 degrees away from torso,
hands clear of thighs, palms forward with a little air between straight fingers, level chin and gaze.
Parallel feet hip-width apart on a common level, toes pointing forward. No twist or lean."""
CAMERAS = """Exactly four uncropped full-length orthographic views of ONE motionless digital adult in a
single horizontal row, equal cell widths. From left to right: direct FRONT, exact PROFILE facing
image LEFT, direct BACK, exact PROFILE facing image RIGHT. Rotate entire model about vertical
axis in 90 degree increments, including head. In profile the far foot is hidden by the near foot.
Mid-height level camera, parallel projection. Identical scale and proportions throughout, skulls
and soles aligned, crown to toe fills 92 percent of frame height. Centre in each cell with clear
air on every side. Pure white background, no ground, no shadows on background, no text or guides."""
LOOK = """A photorealistic technical 3D modelling sheet of one fictional adult character.
Hairless model with completely smooth bare scalp, no brows, lashes, beard, stubble or body hair.
Neutral expression with closed relaxed lips. Broad diffuse even studio light, minimal shading,
natural skin tones, preserve small asymmetric skin markings. No contrast grade or smoothing."""
DESIGN = {
    "arun": "Medium build, compact torso and shoulders, moderately soft waist and ordinary muscle tone.",
    "mara": "Sturdy athletic build, substantial shoulders and forearms, strong legs, natural waist, no exaggerated muscle definition.",
    "ivar": "Tall older adult with a long torso, broad ribcage, softer waist, long limbs and age-appropriate skin on the arms and legs.",
    "ren": "Light build, slender shoulders, long limbs and a softly rounded abdomen.",
    "orla": "Fair skin with scattered freckles on cheeks and arms, round face, green eyes. Ordinary curvy build, relaxed abdomen, broad hips, strong thighs and calves.",
}


def design(name):
    recipe = read_design(name)
    age = recipe["ageYears"]
    if not 18 <= age <= 100 or recipe["frame"] not in ("male", "female"):
        raise ValueError("Expected an adult design")
    return (
        f"{age} year old {recipe['frame']} adult, {round(recipe['height'] * 100)} cm. "
        + DESIGN.get(
            name,
            "Everyday build, natural adult proportions, realistic soft tissue and relaxed abdomen.",
        )
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


IDENTITY = """Use the attached fictional character design for exact facial identity, skull proportions,
age, complexion and pigment pattern. Carry these naturally across the exposed skin."""
EIGHT = """Exactly eight uncropped full-length orthographic views of ONE motionless digital adult in a
strict grid of FOUR columns by TWO rows. Equal cells. Rotate the whole model including the head
by 45 degrees each step. Top row left to right: direct FRONT, front three-quarter facing image left,
exact PROFILE facing image LEFT, rear three-quarter facing away toward image left.
Bottom row: direct BACK, rear three-quarter toward image right, exact PROFILE facing image RIGHT,
front three-quarter toward image right. In profile the far foot is hidden by the near foot.
Mid-height level camera, parallel projection. Identical scale and proportions throughout, skulls
and soles aligned, crown to toe fills 92 percent of cell height. Centre in each cell with clear
air on every side. Pure white background, no ground, no shadows on background, no text or guides."""


def anchor(name, multi=False):
    path = ROOT / f".cache/surface80/sheets/{name}/137-clean/colour/sheet.jpg"
    code = sha(path)
    if (
        json.loads((ROOT / f".cache/surface80/subjects/{name}~clean.json").read_text())[
            "sheet"
        ]
        != code
    ):
        raise ValueError("Unreviewed source")
    with Image.open(path) as im:
        if multi:
            w, h = im.width / 5, im.height / 2
            tile = Image.new("RGB", (4 * 640, 2 * 686), "white")
            for i in range(8):
                x, y = i % 5, i // 5
                patch = im.crop(
                    (round(x * w), round(y * h), round((x + 1) * w), round((y + 1) * h))
                )
                tile.paste(
                    patch.resize((640, 686), Image.Resampling.LANCZOS),
                    ((i % 4) * 640, (i // 4) * 686),
                )
        else:
            tile = im.crop((0, 0, im.width // 5, im.height // 2))
            tile.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        tile.save(out, format="PNG")
    return code, out.getvalue()


MAPS = {
    "depth": """Encode the first visible surface as linear grayscale CAMERA DEPTH. Pure BLACK background
including between fingers. Nearer = brighter. Centre plane of torso gray 128. Surface 50 cm nearer
gray 240, 50 cm farther gray 16. Use the same range in each cell. Each camera faces its own
visible side. A hand in front of the hip in profile is much nearer and lighter than the hip.
Preserve discontinuities at overlaps. Smooth gradients on round surfaces, no contours or lighting.""",
    "normal": """Compute camera-space surface normals for the FIRST visible surface. Pure BLACK background
including between fingers. Use image X right, Y up, Z towards lens. RGB = 127.5 times (1-nx,1+ny,1+nz).
Flat front (128,128,255), left-facing red (255,128,128), right-facing teal (0,128,128), upward
green (128,255,128), downward purple (128,0,128). Preserve detailed changes of slope and sharp
edge transitions. Never encode depth, outlines or lighting.""",
}
LOCK = """Return a single lossless map for this exact pixel grid. Lock every silhouette, centre,
margin, internal feature, pose and apparent size to this image. Each view has its OWN camera axes.
No labels, legend, reframing or rearrangement. Ignore pigment, texture and shadows.
Treat garments as smooth close-fitting surfaces. No wrinkles or seams in the prediction."""
PART_DEPTH = """Measure a technical camera depth field on the exact six input tiles. No colour
or lighting. An orthographic imaging volume 24 cm deep surrounds each hand or foot. Place the
middle of the palm, or the middle of the foot, at its own tile centre plane at gray 128. Use one
and the same LINEAR scale in all tiles. One centimetre closer to the camera adds exactly 9 gray
levels. A 3 cm step is 27 levels. Gray 20 is 12 cm behind centre. Gray 236 is 12 cm in front.
The palm is shallow in front and back views. The thumb edge reveals its thickness. The side of a
foot is narrow in depth. The nearer part of an overlapping digit hides the underlying surface.
Only encode the first surface, no shadows or outlines. Pure black background, including all gaps
between digits. Copy every view, silhouette and location exactly. No text or calibration marks."""
REGIONS = {
    "detail": (
        "3:2",
        """Technical detail for the 3D scan, three columns by two rows of equal square cells.
Match visible proportions, folds, marks and fingernail shapes in the source. Sharply resolved.
Top row: the adult's anatomical RIGHT hand, on the LEFT in the source front view.
Show wrist at top, fingertips down, same gentle spread and rotation about the wrist in each.
1. Open palm facing viewer, THUMB ON IMAGE LEFT. 2. Dorsal view with nails, THUMB ON IMAGE
RIGHT. 3. Exact side from the thumb edge, thumb in foreground. Keep all five digits.
Bottom row: same adult's anatomical RIGHT foot and ankle, held flat, same shape and toe lengths.
4. Instep from above, toes down and big toe on image RIGHT.
5. Outer side profile, toes pointing image RIGHT, little toe nearest, heel on image left.
6. Sole from directly below, toes down and big toe on image LEFT.
Orthographic, identical scale within each row. Clear white margin around every fingertip,
toe and heel. Soft even studio light without shadows on white. No text or dividers.""",
    ),
    "check": (
        "21:9",
        """Create a new orthographic technical reference from FOUR additional cameras
around the fully clothed digital model. A single horizontal row of four cells. One adult.
Keep the exact same opaque blue swimsuit, pose and scale. Do not bend or move any joint.
1. Level front oblique from 25 degrees, face towards image left.
2. Level rear oblique, 25 degrees off the back, facing away to image left.
3. Elevated front view, camera looking DOWN 35 degrees, see the scalp and tops of feet.
4. Lowered front view, camera looking UP 35 degrees, see under the jaw and soles of feet.
Keep full standing figure including hands, toes and scalp with white margin all around in
each cell. No shadows, text, guides or borders. Preserve the true foreshortening.""",
    ),
    "bust": (
        "16:9",
        """Exactly THREE views in one horizontal row, equal cell widths.
Front, left facing profile and front three-quarter facing image right. Only the head and shoulders,
crown to upper chest including both shoulder joints, top of same opaque uniform. Keep arms and pose.
Orthographic. Bright white background. Identical scale. Preserve fine skin detail, pores, markings,
subtle lines, eyelid margins. No cast shadows, text, borders, extra views or labels.""",
    ),
    "extremities": (
        "3:2",
        """Create a 3 column by 2 row atlas of SIX isolated orthographic close-up
views. Top row: the same adult's RIGHT hand seen from the palm, back and thumb edge. Fingers
point down in all three, gentle spread with visible gaps. Include wrist and short forearm.
Bottom row: their RIGHT foot seen from directly above, outer side and directly underneath (sole),
in the same natural standing shape. Include ankles. Whole hand or whole foot centred in each cell
with clear space. Match scale across each row. Preserve fingerprints, fine creases, tendons, nails,
skin texture and markings. Pure white background, no text, lines, shadows or extra views.""",
    ),
}


def parent(name, role):
    slot = BANK / "inputs" / name / role
    folder = (
        slot / "retry"
        if (slot / "retry/image.png").exists()
        and not (slot / "first/image.png").exists()
        else slot / "first"
    )
    outcome = json.loads((folder / "outcome.json").read_text())
    details = json.loads((folder / "submission.json").read_text())
    data = (folder / "image.png").read_bytes()
    if (
        outcome["status"] != "received"
        or outcome["sha256"] != digest(data)
        or details["subject"] != name
        or details["role"] != role
    ):
        raise ValueError("Invalid parent")
    return outcome["sha256"], data, details["config"]


SHADED = """Use two opaque matte blue digital costume regions. One extends from the collarbones
over the whole chest and upper back, the other covers pelvis, seat and upper thighs completely.
The waist, arms and legs show natural skin. Bare feet. No garment simulation. These blue regions
are part of the continuous smooth digital model, with the same full three-dimensional diffuse
shading and gentle ambient occlusion as the skin. Neutral modest mannequin detail in blue areas.
Retain the individual rounded masses, natural drape under gravity and contour turning under
the lower chest into the ribcage. Leave the resting chest unlifted with no flattening or
pressure from the costume. No fabric texture, seams, elastic, hems, ridges or folds."""
SWIM = """For a technical 3D modelling and skin texture reference. Dress the adult in a plain
fully opaque matte blue two-piece swimsuit. A simple scoop-neck swim top with slim straps,
open shoulder blades and a narrow back panel, full coverage over the whole bust. Matching
standard swim briefs, full coverage of pelvis and seat, ending at the hip joint. Bare feet.
Clear views of the neck, shoulders, back, waist, upper legs and arms for texture matching.
Keep the original natural resting body shape. No pads, lift, elastic compression or shaping.
No ties, hardware, stripes, seams or decorations. Neutral technical pose."""
MINIMAL = """For a 3D modelling team recording body proportions and skin texture. The adult
wears a simple fully opaque matte blue two-piece digital swimsuit. Slim shoulder straps,
open back with one flat narrow crosspiece, full bust coverage, and classic full-seat swim
briefs covering the pelvis completely, no shorts. Keep the shoulders, shoulder blades, waist,
arms, thighs and lower legs clear for the texture study. Bare feet. Model the swimsuit as
two continuous blue material regions on the digital character, with natural curved shading
and no cloth simulation. Neutral smooth modest finish, no pad, hem, knot, strap pressure or
elastic. Retain the natural weight of each form at rest with a clear turn under the lower
chest into the ribcage, no lift or compression, relaxed abdomen and natural hips."""
STANDARD = """For a technical 3D modelling and skin texture study. Dress the adult in a fully
opaque matte blue two-piece digital swimsuit. A simple scoop-neck top with slim straps,
open back and one narrow back panel, full coverage of chest. Classic swim briefs covering
the pelvis and seat fully, with a clear view of upper thighs. Bare feet. No accessories.
Build these as blue material regions on the continuous digital character. No seams, fasteners,
buckles, hems, elastic, fabric folds or wrinkles. Preserve the same natural diffuse shading
and occlusion across each colour change, no thickness, shaping or strap pressure. Preserve
each form at rest under gravity and the natural contours turning under the lower chest into
the ribcage. Relaxed abdomen and hips, no lift or compression. Neutral modest mannequin
finish over all covered areas."""
VEST = STANDARD.replace(
    "A simple scoop-neck top with slim straps,",
    "A short, flat mens swim vest ending at the lower ribs with wide shoulder straps,",
)
STANCE = """Freeze a low symmetrical A-pose. Straight elbows, arms angled 26 degrees from
torso, hands clear of thighs. In front view show BOTH complete open palms facing camera,
thumbs out, four fingers pointing down with daylight between fingers. Keep the exact wrist
rotation as the body turns. Feet parallel, hip width apart, same ground plane, toes pointing
forward. No twist, no lean. Level chin and gaze."""
WIDE = STANCE.replace("low symmetrical", "wide symmetrical").replace(
    "26 degrees", "45 degrees"
)
SCAN = """Record the adult in standard opaque anthropometric scanwear. Matte azure blue,
thin seamless non-forming scan top with full chest coverage, narrow shoulder straps, low back
and separate soft panels. A matching laser-cut edge scan brief fully covers the pelvis and
seat and leaves the upper legs clear. Light contact with no compression or suspension. No
padding, underwires, elastic bands, wrinkles or decorations. Leave the shoulder blades,
lower ribs, navel and hip landmarks visible for surface measurement. Bare feet. Preserve
the natural contour and weight at rest, including the turn under the lower chest."""
ZONES = """Produce a colour scan for a 3D modelling team with two fully opaque matte blue
privacy masks in the colour channel. A broad local blue mask fully covers the entire bust
on the front and sides. It ends at the sides of the chest so the back and shoulders remain
clear for skin measurement. A continuous lower mask fully covers the pelvis and entire seat
up to the hip line. Keep the waist and legs visible. Bare feet. The mask is a colour attribute
of the scan, with no straps, back band, thickness, seams, support, pressure or surface relief.
The blue areas have smooth neutral mannequin detail with continuous diffuse shading. Record
the natural weight and contours at rest, including the turn under the lower chest into the
ribcage. No lifting or flattening. Same mask coordinates in every view."""
LOCAL = """Technical colour scan with opaque blue material IDs on the continuous digital
surface. Record skin texture on the shoulders, entire back, lateral ribs, waist, upper hips
and upper legs. Bare feet. Apply the following fixed fully opaque blue coverage on every view.
Upper region: two broad rounded blue areas joined at the centre, covering the whole bust
including the sides and lower contours. Follow the individual curves with a scalloped outline,
leaving the shoulders, back, underarms and ribcage clear. No straight band or straps.
Lower region: a low curved blue area covering the pelvis and full seat, ending at the hip creases.
Keep the waist, hip bones and thighs clear. No high horizontal waist edge.
These are changes of surface colour only with zero thickness. Fully opaque, neutral featureless
mannequin finish inside the blue areas. Preserve continuous soft shading, weight, individual
rounded forms at rest and the visible turn under the lower chest. No ridges or indents at a
colour boundary. Preserve the same dimensions, relaxed posture and diffuse light in every cell."""
BEACH = """For a technical 3D scan, assign a fully opaque matte blue two-piece swimsuit
as a colour attribute of the digital model. Use a classic beach bikini cut. The top has
a V neckline, complete opaque bust coverage and open shoulders and back. The bottom has
a low curved waist and high leg openings with narrow solid sides, a conventional bikini
back and secure opaque coverage of the pelvis and seat. Preserve visible skin texture at
the centre of the neckline, shoulder blades, hip bones and upper thighs. Bare feet.
No strings, hardware, pads, support or compression. Flat blue material IDs, zero thickness,
no raised edges or seam lines, smooth modest mannequin detail in covered areas. Retain the
natural contour under gravity. Keep the coverage identical at every rotation."""
CONTOUR = """Technical 3D scan with two fully opaque blue privacy masks printed as
material IDs on the colour channel. The upper mask is a single connected shape with a
pronounced V neckline at centre front and rounded sides, covering the whole bust. The
mask ends on the sides of the chest, with shoulder blades, back, shoulders and neck clear.
The lower mask is a classic high-leg bikini shape with low curved waist and slim solid
side panels. Fully cover the pelvis and seat. Keep the hip bones and upper thighs visible.
Bare feet. The colour masks are opaque and matte, smoothly shaded with neutral mannequin
detail. They have no thickness, straps, back band, seams, support, pressure or surface
relief. Retain the natural weight at rest and the visible turn under the lower chest.
Hold mask coordinates constant through the rotation. No additional accessories."""
ANCHORED = ("multi", "scan", "zones", "local", "beach", "recut", "contour")
COVERAGE = {
    "beach": BEACH,
    "recut": BEACH,
    "contour": CONTOUR,
    "scan": SCAN,
    "zones": ZONES,
    "local": LOCAL,
    "multi": STANDARD,
    "wide": STANDARD,
    "atlas": STANDARD,
    "fine": STANDARD,
    "swim": SWIM,
    "paint": MINIMAL,
    "matched": SUIT,
    "shaded": SHADED,
    "orbit": SHADED,
    "panels": """Fully clothed with two flat, solid opaque matte cerulean costume panels assigned as
material IDs in a 3D modeling program. Upper panel covers the entire chest up to collarbones,
shoulders and upper back. Lower panel covers the pelvis, seat and upper thighs completely.
Abdomen remains visible. Smooth modest mannequin finish across covered regions. Bare feet.
These are digital surfaces without garment physics or edge geometry. Model natural resting
weight under gravity, no lift or flattening of the chest, relaxed abdomen and hips, no
indentations at boundaries. No elastic, seams, ribbing, edge shadows, folds or wrinkles.""",
    "shell": """Fully clothed in a solid opaque matte cerulean sleeveless digital unitard from high
round neck to upper thighs. Shoulders, chest, waist, pelvis and seat fully covered. A single
smooth modest mannequin shell with no internal divisions. Bare feet. Use a single material
ID with no garment physics or thickness. No elastic, hems, seams, edge shadows, folds or
wrinkles. Sculpt natural resting weight under gravity, no lift or flattening of the chest,
relaxed abdomen and hips, no indentations at the colour changes.""",
}


SMOOTH = (
    LOCK.split("Treat garments")[0]
    + """Technical modelling data only, no colour render. Make the clothing invisible to this
measurement pass. Return the continuous, featureless mannequin surface across covered areas.
Keep the same outer silhouette, mass, weight and proportions. Interpolate smoothly across the
clothing boundaries from adjacent surfaces. Completely omit straps, fasteners, seams, folds,
elastic, pressure ridges, hems, logos and all garment edges from the field. Keep natural changes
of slope, separate limbs and digits and real depth steps. No intimate detail."""
)


def reference_bytes(data):
    """Keep the original grid. Use a high quality transfer copy for large parents."""
    if len(data) <= 14_000_000:
        return data
    with Image.open(io.BytesIO(data)) as im:
        rgb = im.convert("RGB")
        for quality in (96, 93, 90, 85):
            out = io.BytesIO()
            rgb.save(out, format="JPEG", quality=quality, subsampling=0)
            if out.tell() <= 14_000_000:
                return out.getvalue()
    raise ValueError("Reference too large")


def apparel(name, role):
    if role == "contour" and read_design(name)["frame"] == "male":
        return CONTOUR.replace("whole bust", "chest and pectorals").replace(
            "classic high-leg bikini shape", "classic men's high-leg swim brief shape"
        )
    if (
        role in ("fine", "atlas", "wide", "multi")
        and read_design(name)["frame"] == "male"
    ):
        return VEST
    return COVERAGE.get(role, SUIT)


def read_design(name):
    return json.loads((ROOT / "sources" / name / "recipe.json").read_text())


def plan(name, role):
    base, _, part = role.partition("-")
    if base not in (
        "body",
        "guided",
        "eight",
        "smooth",
        *FIELD_PARENTS,
        "scaled",
        *COVERAGE,
    ):
        raise ValueError(role)
    if base in ("smooth", *FIELD_PARENTS) and part not in MAPS:
        raise ValueError(role)
    if base == "scaled" and part != "detail-depth":
        raise ValueError(role)
    if part:
        source_role = {
            "smooth": "swim",
            **FIELD_PARENTS,
        }.get(base, base)
        if part in {
            "extremities-depth",
            "extremities-normal",
            "detail-depth",
            "detail-normal",
        }:
            source_role, part = base + "-" + part.split("-")[0], part.split("-")[1]
        if base == "scaled":
            source_role = "fine-detail"
        source, data, config = parent(name, source_role)
        if base in FIELD_PARENTS:
            config = dict(config, image_size="4K")
        if base in (
            "atlas",
            "fine",
            *FIELD_PARENTS,
            *ANCHORED,
        ):
            data = reference_bytes(data)
        if base == "scaled" or (
            base in ANCHORED and part == "depth" and source_role.endswith("-detail")
        ):
            prompt = PART_DEPTH
        elif part in MAPS:
            prompt = "\n".join(
                (
                    SMOOTH
                    if source_role in ("swim", "atlas", "fine", "wide", *ANCHORED)
                    and base != "swim"
                    else LOCK,
                    MAPS[part],
                )
            )
        elif part in REGIONS:
            ratio, layout = REGIONS[part]
            prompt = "\n".join(
                (
                    LOOK,
                    "This is a close-up study of the EXACT SAME adult in the supplied sheet. Keep identity, age, build, anatomy, colour and distribution of markings.",
                    layout,
                )
            )
            config = dict(config, aspect_ratio=ratio, image_size="4K")
        else:
            raise ValueError(role)
    elif role == "recut":
        source, data, config = parent(name, "zones")
        data = reference_bytes(data)
        prompt = (
            """Revise only the cut of the opaque blue swimwear in this eight-view
character reference. Return the original sheet at the same size, preserving each silhouette,
face, posture, lighting, skin tone and visible skin marks in the exact same pixel positions.
Do not reshape the body. Preserve the white margins and the four-by-two camera layout.
"""
            + BEACH
        )
    else:
        source, data = (
            (None, None) if role == "body" else anchor(name, multi=role in ANCHORED)
        )
        prompt = "\n".join(
            (
                LOOK,
                *([IDENTITY] if data else []),
                design(name),
                *(
                    [
                        "Full, naturally heavy bust with broad attachment, lower fullness and visible forward projection in profile. Preserve soft tissue at rest under gravity, without support, compression or artificial lift. Balanced everyday posture."
                    ]
                    if role in COVERAGE and name == "orla"
                    else []
                ),
                apparel(name, role),
                WIDE
                if role == "wide"
                else STANCE
                if role in ("atlas", "fine", *ANCHORED)
                else POSE,
                EIGHT
                if role in ("eight", "orbit", "atlas", "fine", "wide", *ANCHORED)
                else CAMERAS,
            )
        )
        config = dict(
            type="image",
            mime_type="image/png",
            image_size="8K" if role in ("fine", *ANCHORED) else "4K",
            aspect_ratio="16:9"
            if role == "wide"
            else "5:4"
            if role in ("eight", "orbit", "atlas", "fine", "wide", *ANCHORED)
            else "21:9",
        )
    return dict(
        subject=name,
        role=role,
        model=MODEL,
        config=config,
        thinking="high",
        prompt=prompt,
        parent=source,
        input=digest(data) if data else None,
        calls=1,
        retries=0,
        forecastUSD=0.5 if config["image_size"] == "8K" else 0.25,
    ), data


def send(folder, details, data):
    if os.getenv("THRUM_OFFLINE") == "1":
        raise RuntimeError("Offline")
    if (BANK / "limit-to").exists() and details["subject"] != (
        BANK / "limit-to"
    ).read_text().strip():
        raise RuntimeError("Cast generation paused before submission")
    key = secret("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Missing credential")
    if shutil.disk_usage(ROOT).free < 400_000_000:
        raise RuntimeError("Insufficient free disk space")
    parts = []
    for raw in (data if isinstance(data, tuple) else (data,) if data else ()):
        parts.append(
            dict(
                type="image",
                mime_type="image/jpeg" if raw.startswith(b"\xff\xd8") else "image/png",
                data=base64.b64encode(raw).decode(),
            )
        )
    body = dict(
        model=MODEL,
        store=False,
        response_format=details["config"],
        generation_config=dict(thinking_level=details["thinking"]),
        input=parts + [dict(type="text", text=details["prompt"])],
    )
    if "seed" in details:
        body["generation_config"]["seed"] = details["seed"]
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "submission.json").write_text(json.dumps(details, indent=2))
    start = time.monotonic()
    report = dict(status="unknown")
    try:
        r = requests.post(
            "https://generativelanguage.googleapis.com/v1beta/interactions",
            json=body,
            headers={"x-goog-api-key": key, "Api-Revision": "2026-05-20"},
            timeout=(60, 600),
            allow_redirects=False,
        )
        report.update(http=r.status_code, status="failed")
        if r.status_code != 200:
            # Keep provider details only in the private receipt, including
            # non-quota failures. An error never triggers an automatic retry.
            (folder / "provider-error.json").write_bytes(r.content)
            if r.status_code == 429:
                message = r.text.lower()
                report["limitHints"] = [
                    s
                    for s in (
                        "spend",
                        "billing",
                        "cap",
                        "per day",
                        "daily",
                        "per minute",
                        "perminute",
                        "perday",
                        "resource_exhausted",
                        "retry",
                        "quota",
                        "capacity",
                        "project limit",
                    )
                    if s in message
                ]
                report["cooldown"] = r.headers.get("Retry-After")
            raise RuntimeError(f"HTTP {r.status_code}")
        result = r.json()
        images = [
            p
            for step in result["steps"]
            if step["type"] == "model_output"
            for p in step.get("content", [])
            if p["type"] == "image"
        ]
        report.update(
            outputs=len(images), usage=result.get("usage"), model=result.get("model")
        )
        if len(images) != 1:
            raise RuntimeError("Unexpected image count")
        raw = base64.b64decode(images[0]["data"], validate=True)
        (folder / "response.bin").write_bytes(raw)
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            if im.format != "PNG":
                raise ValueError("Expected PNG")
            (folder / "response.bin").rename(folder / "image.png")
            report.update(status="received", size=im.size, sha256=digest(raw))
    finally:
        report["seconds"] = round(time.monotonic() - start, 3)
        (folder / "outcome.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=DEV)
    parser.add_argument("role")
    parser.add_argument("--submit", help="Exact plan digest, available in the dry run")
    parser.add_argument("--attempt", default="first")
    args = parser.parse_args()
    if not re.fullmatch("[a-z0-9-]+", args.attempt):
        parser.error("Invalid attempt")
    details, data = plan(args.name, args.role)
    details["attempt"] = args.attempt
    code = digest(json.dumps(details, sort_keys=True).encode())
    folder = BANK / "inputs" / args.name / args.role / args.attempt
    if not args.submit:
        print(json.dumps(dict(**details, exists=folder.exists(), pin=code), indent=2))
    elif args.submit != code:
        parser.error("Plan changed")
    else:
        send(folder, details, data)


if __name__ == "__main__":
    main()
