"""One private Phase 1 observation. Deliberately separate from offline jobs."""

import argparse
import base64
import io
import json
import os
from pathlib import Path
import sys
import time

from PIL import Image
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from banana import MODEL, publish, secret, sha  # noqa: E402

DESIGNS = {
    "orla": """Full body of a fictional adult, Orla, a 26 year old
woman of ordinary curvy build, 171 cm, strong thighs and calves, relaxed abdomen, short wavy copper bob
behind ears, freckles and green eyes. Fully dressed in a plain matte slate blue opaque sleeveless single
piece athletic suit from shoulders to mid thigh with a high round neck. Bare feet. No props. Low A pose,
arms straight out 23 degrees from sides, fingers down and clear of thighs, feet hip width apart, level gaze.
Show the entire figure from crown to toes. Rotate head and body together.""",
    "gatehouse": """One original tiny freestanding ochre stucco gatehouse, a simple rectangular building.
Flat roof, crisp right angles. Wide tall open rectangular passage centred through ground storey from front
to back showing the white background through the middle. Thick piers. Three equally sized recessed square
dark blue windows in a row upstairs on the front, just one on rear. Solid unbroken flat side walls. A thin
slightly overhanging dark red flat slab caps the roof. Nothing else. Show the complete building alone.""",
    "dragon": """A single original small moss green dragon in a standing pose on four separated legs,
amber belly, two swept gold horns and two thin triangular bat wings half raised in a wide V with rust-orange
membranes. Long neck, head facing straight ahead, closed mouth. Thick tapering tail held out behind and
curling slightly toward the dragon's own right. Clear negative spaces between wings, neck, feet and tail.
Show the whole dragon including wing tips and tail, fully in frame. Keep the same limb count and pose.""",
}
ORBIT = """Make a precise 3D modelling turnaround sheet. Exactly TEN isolated orthographic renders of a single
unchanging 3D model in a strict grid of FIVE equal columns by TWO equal rows. One subject per cell.
Pure white background including all gaps, no ground, no shadows on background, no text, lines or frames.
Realistic materials with broad diffuse studio illumination. Clear air around every object on all sides.
Use an identical frozen pose and proportions, centred in each cell. Only the camera orbits.
First row left to right: direct FRONT, front three-quarter turned toward image left, exact SIDE facing
image left, rear three-quarter facing away toward image left, direct BACK.
Second row left to right: rear three-quarter toward image right, exact SIDE facing image right,
front three-quarter toward image right, elevated FRONT looking down 45 degrees from above,
low FRONT looking up 45 degrees from below. First eight cameras horizontal at mid height.
"""
FIELDS = {
    "depth": """Encode a linear orthographic camera depth pass for the first visible surface. Pure black
background (also holes). Use continuous neutral grayscale, nearer is BRIGHTER. The subject's rotation
centre is gray 128. A surface half the largest subject dimension closer is gray 240 and half that
dimension further away is gray 16. Use smooth accurate gradients and flat constant values on frontal
planes. Keep real depth steps at overlaps, do not outline. Ignore pigment, texture and lighting.""",
    "normal": """Compute camera-space surface normals for the first visible surface. Pure black background
(also holes). Use image X right, Y up, Z towards lens. RGB = 127.5 times (1-nx,1+ny,1+nz).
Flat front (128,128,255), left-facing red (255,128,128), right-facing teal (0,128,128), upward
green (128,255,128), downward purple (128,0,128). Keep fine changes of slope and sharp edge transitions.
Remove pigment, texture, lighting and shadows.""",
}
LOCK = """Return a single lossless map for this exact pixel grid of ten separate views in two rows of five.
Keep every silhouette, centre, margin, internal feature, pose and apparent size registered exactly
to this image. Each view has its OWN camera axes. No labels, legend, reframing or rearrangement.
"""


def request(subject, role, review, submit):
    folder = ROOT / ".cache/sculpt81/inputs" / subject
    ratio = "4:3" if subject == "orla" else "21:9"
    source = None
    if role != "sheet":
        receipt = json.loads((folder / "sheet.json").read_text())
        source = folder / receipt["file"]
        if not review or sha(source) != review or receipt["sha256"] != review:
            raise ValueError("Specify the exact reviewed sheet digest")
    prompt = ORBIT + DESIGNS[subject] if role == "sheet" else LOCK + FIELDS[role]
    parts = []
    inputs = {}
    if source:
        with Image.open(source) as im:
            data = base64.b64encode(source.read_bytes()).decode()
            parts.append(dict(type="image", mime_type=Image.MIME[im.format], data=data))
        inputs[source.name] = sha(source)
    config = dict(
        type="image", mime_type="image/png", image_size="4K", aspect_ratio=ratio
    )
    details = dict(
        model=MODEL,
        prompt=prompt,
        config=config,
        inputs=inputs,
        thinking="high",
        seed=None,
        reviewedSheet=review,
    )
    if not submit:
        print(json.dumps(details, indent=2))
        return
    if os.getenv("THRUM_OFFLINE") == "1":
        raise RuntimeError("Offline")
    key = secret("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("No credential")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{role}-submission.json").open("x") as out:
        json.dump(details, out, indent=2)
    start = time.monotonic()
    report = dict(status="failed")
    try:
        body = dict(
            model=MODEL,
            store=False,
            response_format=config,
            generation_config=dict(thinking_level="high"),
            input=parts + [dict(type="text", text=prompt)],
        )
        r = requests.post(
            "https://generativelanguage.googleapis.com/v1beta/interactions",
            json=body,
            headers={"x-goog-api-key": key, "Api-Revision": "2026-05-20"},
            timeout=(60, 600),
            allow_redirects=False,
        )
        report["http"] = r.status_code
        if not r.ok:
            raise RuntimeError("HTTP " + str(r.status_code))
        payload = r.json()
        images = [
            p
            for s in payload["steps"]
            if s["type"] == "model_output"
            for p in s.get("content", [])
            if p["type"] == "image"
        ]
        report.update(
            outputs=len(images),
            usage=payload.get("usage"),
            revision=payload.get("model"),
        )
        if len(images) != 1:
            raise ValueError("Unexpected image count")
        raw = base64.b64decode(images[0]["data"], validate=True)
        (folder / (role + "-response.bin")).write_bytes(raw)
        with Image.open(io.BytesIO(raw)) as im:
            if im.format != "PNG":
                raise ValueError("Expected PNG")
            name = role + ".png"
            publish(
                folder / name,
                im,
                dict(details | report, file=name, status="received"),
                raw,
            )
            report.update(status="received", sha256=sha(folder / name))
    finally:
        report["seconds"] = round(time.monotonic() - start, 3)
        (folder / f"{role}-outcome.json").write_text(json.dumps(report, indent=2))
        print(report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("subject", choices=DESIGNS)
    cli.add_argument("role", choices=["sheet", *FIELDS])
    cli.add_argument("--review")
    cli.add_argument("--submit", action="store_true")
    request(**vars(cli.parse_args()))
