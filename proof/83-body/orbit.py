"""Reconstruct the archived Nano Banana requests for accounting. No submission path."""
import io
import json
from pathlib import Path
import sys
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "82-references"))
import capture
import character_sheet
import designs

SUBJECT = "orla"
ROLE = "orbit83"
ROOT = capture.BANK / "inputs" / SUBJECT / ROLE
DESIGN = "3c8622bf14b54809f9d9483509be5e12c8d2370d6d4f61f18c66c8ddb229d471"
FRONT = "0824ca44015a0fcf68af7d502fc61ca52c9dd85eb6f75d4fc872632d0d8e3019"

CAMERAS = {
    "front": "Exact direct FRONT elevation. Both ears equally visible. Face, chest, knees, palms and toes square to camera.",
    "left45": "FRONT three-quarter view. The whole figure including head, hips, hands and feet points diagonally 45 degrees toward IMAGE LEFT and toward the viewer as in the second panel. Both eyes in view.",
    "left": "Exact 90 degree left-facing PROFILE, as in panel three of the design. Nose and toes point toward the left edge of the picture. See only one eye and one ear. Align far shoulder, hip, knee and foot behind near ones. The near arm hangs straight down in projection, palm edge on.",
    "left135": "REAR three-quarter view, looking at her back and one side. The whole figure faces diagonally away from camera 45 degrees toward IMAGE LEFT. See the back of her head with one ear and a little cheek on the LEFT edge. Heels visible. No eye contact.",
    "rear": "Exact direct BACK view. Face and toes pointing away from camera. Back of head, both ears, back of neck, backs of hands and heels visible, symmetrical, like panel four.",
    "right135": "REAR three-quarter view, looking at her back and one side. The whole figure faces diagonally away from camera 45 degrees toward IMAGE RIGHT. See the back of her head with one ear and a little cheek on the RIGHT edge. Heels visible. No eye contact.",
    "right": "Exact 90 degree right-facing PROFILE. Nose and toes point toward the RIGHT edge of the picture. See only one eye and one ear. Align far shoulder, hip, knee and foot behind near ones. The near arm hangs straight down in projection, palm edge on.",
    "right45": "FRONT three-quarter view. The whole figure including head, hips, hands and feet points diagonally 45 degrees toward IMAGE RIGHT and toward the viewer. Both eyes in view.",
    "high": "Elevated front three-quarter view. The figure faces 45 degrees toward image left and toward camera. A high camera looks DOWN 35 degrees from above, showing the top of the bald head, shoulders and tops of the feet. Her head stays level, eyes on the distant horizon.",
    "low": "Low rear three-quarter view from BELOW the feet. The figure faces away and 45 degrees toward image right. Camera looks UP 35 degrees at the back of the standing figure on a transparent level floor. Show the soles, heels, backs of both hands and back of the head. No floor line or reflection.",
}
DESCRIPTION = """Make ONE high resolution full-length studio photograph for a technical 3D character modelling reference. Exactly one person and one view, from crown through toes.
The attached four views show the approved design of the SAME fictional adult woman, age 26, 171 cm. Match her proportions and her specific face exactly. Preserve the spacing and shape of her green eyes, lids, nose, cheeks, chin, lips and slight closed mouth smile. Keep her fair skin, flushed cheeks and dense fine freckles. Match her head size, sloping shoulders, full upper arms, very full naturally projecting bust as seen in profile, waist, softly rounded abdomen, broad hips, full thighs and calves. No slimming, reshaping or retouching.

For the scan make her completely bald and hairless with smooth scalp, no eyebrows or lashes. Replace her outfit with fully opaque matte cobalt blue scan coverings. Two separate round upper panels completely cover the breasts. A tapered front pelvic panel and broad rounded back panel fully cover the groin and seat, with the outer hips clear. Maintain opaque modesty coverage from every angle. Flush seamless surfaces, colour only, no straps, raised rims, fabric folds, compression or lift. Let continuous natural shading pass over the blue. Bare feet. No accessories.

Freeze a symmetrical low A pose. Stand tall, head level, gaze straight ahead relative to torso. Straight relaxed arms 22 degrees out from vertical, elbows extended, palms facing forward, thumbs out, four long fingers pointing down with a small gap between each. Hands well clear of thighs. Weight even, feet parallel hip width apart, toes forward. No twist or lean.
"""
LEVEL = "Level camera at half the person's height, orthographic long lens perspective."
FINISH = """Centre the entire figure at 92 percent of frame height with clear white margin on ALL sides including fingertips, crown and soles. Pure white seamless background, no cast shadow or graphics. Broad soft even daylight, faithful natural skin colour. Sharp optical focus from face to feet. Preserve fine skin texture, joint creases and nail detail. No text. Return a single photograph."""

SCAN = """Photograph one full-length character for a 3D modelling studio, a single view.
Use the attached four-angle sheet as the character design. It shows the same fictional 26-year-old woman from all sides. Retain the exact face, green eyes, lids, nose, cheeks, chin, lips and small closed-mouth smile. Keep her fair complexion with dense fine freckles. Reproduce the original height, weight, head size and full hourglass silhouette, including the pronounced chest depth in the profile, rounded upper arms, waist, hips, thighs and calves.

Technical scan outfit: opaque matte cobalt-blue two-piece swimsuit. A seamless rounded strapless top with full coverage and matching full-coverage blue briefs. Use a smooth non-compressive fit with no raised edges, padding, creases or trim. Keep the shading of the underlying form continuous. Bare feet. Completely hairless for modelling, smooth bald scalp and no eyebrows or lashes. No accessories.

Symmetrical low A pose. Stand upright with head level, arms 22 degrees from vertical, straight elbows, open palms facing forward, thumbs out, straight fingers slightly spread, hands clear of thighs. Weight balanced. Feet parallel, hip width apart. Face and toes point in the same direction.
"""


PANELS = SCAN.replace(SCAN.split("\n\n")[1], """Technical scan wardrobe: four opaque matte cobalt-blue panels with no fabric relief, like a flat colour layer in a 3D program. Full modesty coverage in every view. Two separate round panels for the top, each covering one entire side of the chest around to the side and lower curve. The bottom has a tapered front panel and wider rounded rear panel covering the pelvis and seat. Outer hips clear. Full opaque coverage. Each panel changes colour only. Shading must continue smoothly through it, without lift, compression, straps, seams, folds, or rims. Bare feet. Completely hairless, smooth bald scalp and no eyebrows or lashes. No accessories.""")


ROTATE = """Produce one ultra sharp full-length photograph of a fictional adult character, 26, for a 3D modelling studio. The first attachment is the approved design sheet for her identity and body proportions. The second attachment is her front scan photograph, which determines the exact stationary pose, equipment, lighting and background. Photograph this same model from one new camera. Output exactly one whole person.

Keep the same smooth hairless bald head, small closed-mouth smile, green eyes, facial features, freckles, weight and build. Preserve the chest projection in the design profile, full arms and thighs, waist and hips. Retain the fully opaque cobalt blue two-piece scan outfit in image two, including both rounded panels of the top and the full coverage blue briefs. Maintain complete modesty coverage. Matte finish flush with the surface without raised seams, fabric folds, trim or compression. Bare feet. No accessories.

Move only the camera. The entire body stays frozen in the same low A pose as the second image. No twist. Head, open palms, knees and toes all face in the same direction relative to the body. Arms slightly out, elbows straight, fingers spread, feet parallel and equally spaced. Keep the same height, same stance, same wrists and straight head.
"""


def guide(attempt, expected):
    raw = (ROOT / attempt / "image.png").read_bytes()
    if capture.digest(raw) != expected:
        raise ValueError(f"Restore {expected} for {attempt}")
    stream = io.BytesIO()
    with Image.open(io.BytesIO(raw)) as im:
        im.thumbnail((2048, 3072), Image.Resampling.LANCZOS)
        im.convert("RGB").save(stream, "JPEG", quality=96, subsampling=0)
    return stream.getvalue()


LOCKED = ROTATE.replace("without raised seams", "with a clear back and no back band, without raised seams").replace(
    "Keep the same height", "The wrists never rotate. Thumb on the outside away from the torso. Hands appear edge-on from the side. Keep the same height")


def prepare(camera="front", size="4K", version=None):
    design, image = designs.approved(SUBJECT)
    if design["sha256"] != DESIGN or design.get("layout") != "four-view":
        raise ValueError(f"Restore the approved sheet {DESIGN}")
    version = version or {"front": "panels", "left": "turn"}.get(camera, "locked")
    instruction = {"scan": SCAN, "first": DESCRIPTION, "panels": PANELS,
                   "turn": ROTATE, "locked": LOCKED}[version]
    attempt = f"{camera}-{size.lower()}" + ("" if version == "first" else "-" + version)
    lens = "Orthographic long lens perspective." if camera in ("high", "low") else LEVEL
    prompt = instruction + "\n" + CAMERAS[camera] + " " + lens + "\n" + FINISH
    data = dict(subject=SUBJECT, role=ROLE, attempt=attempt,
                model=capture.MODEL,
                config=dict(type="image", mime_type="image/png", image_size=size,
                            aspect_ratio="2:3"),
                thinking="high", seed=character_sheet.SEEDS[SUBJECT], prompt=prompt,
                parent=DESIGN, input=DESIGN, calls=1, retries=0,
                forecastUSD={"8K": 0.50, "4K": 0.20}[size])
    if version in ("turn", "locked"):
        anchor = guide("front-4k-panels", FRONT)
        data.update(guide=FRONT, input=[DESIGN, capture.digest(anchor)])
        image = (image, anchor)
    return data, image


def pin(data):
    return capture.digest(json.dumps(data, sort_keys=True).encode())


FIELD = """Return a single lossless technical geometry map for this exact input pixel grid.
The reference is one standing fictional adult model in opaque blue scanwear.
Keep every silhouette, centre, margin, internal feature, pose and apparent size
exactly registered to this image. Maintain the full coverage of the outfit.
The blue is a colour layer of zero thickness on a smooth, continuous opaque surface.
Suppress the garment edges. Continue curvature across the blue areas. No seams,
bands, straps, indentations, raised contours or cloth detail in the field.
Ignore all colours, shadows, freckles, makeup, hair and reflectance. Do not copy
skin colour. No labels, legend or reframing. Preserve the facial planes and the
separate fingers and toes. This is a measurement pass for a 3D modeller.
"""


def field_plan(camera, field, size="4K"):
    if field not in capture.MAPS:
        raise ValueError("Expected depth or normal")
    plan, _ = prepare(camera)
    folder = ROOT / plan["attempt"]
    receipt = json.loads((folder / "outcome.json").read_bytes())
    raw = (folder / "image.png").read_bytes()
    source = capture.digest(raw)
    if (json.loads((folder / "submission.json").read_bytes()) != plan
            or source != receipt["sha256"] or receipt["status"] != "received"):
        raise ValueError(f"Check source and receipt in {folder}")
    # Bound inline request size for photos larger than the front.
    image = raw if len(raw) < 14_000_000 else guide(plan["attempt"], source)
    return dict(plan, attempt=f"{camera}-{size.lower()}-{field}", prompt=FIELD + capture.MAPS[field],
                input=capture.digest(image), guide=source, role=ROLE,
                config=dict(plan["config"], image_size=size),
                forecastUSD={"4K": 0.20, "2K": 0.12}[size]), image


def archived(attempt):
    """Expand a recorded attempt only. Never contact an image service."""
    camera, size, *suffix = attempt.split("-")
    if camera not in CAMERAS or size not in ("4k", "8k") or len(suffix) > 1:
        raise ValueError(f"Unknown attempt {attempt}")
    variant = suffix[0] if suffix else "first"
    if variant in ("depth", "normal"):
        return field_plan(camera, variant, size.upper())[0]
    return prepare(camera, size.upper(), variant)[0]
