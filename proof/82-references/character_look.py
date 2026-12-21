"""One portrait-led, clothed character proposal. Plan by default, never retry."""

import argparse
import json
import re
from pathlib import Path
import capture


def portrait(brief):
    name, slot = brief["subject"], brief["slot"]
    if name not in capture.DEV or not re.fullmatch("fieldlook[0-9]*", slot):
        raise ValueError("Use a development look slot")
    image = (capture.ROOT / "sources" / name / "concept.png").read_bytes()
    if capture.digest(image) != brief["portrait"]:
        raise ValueError("Portrait changed")
    return image


def plan(brief):
    fields = {"subject", "slot", "portrait", "identity", "build", "wardrobe"}
    build_first = brief.get("layout") == "build-first"
    if set(brief) != fields | ({"layout"} if build_first else set()):
        raise ValueError("Use a fresh visual brief with identity, build and wardrobe")
    image = portrait(brief)
    prompt = "\n\n".join(
        [
            "One photorealistic full-length image of the same fictional adult as the attached portrait. Preserve the exact facial proportions, skin detail and expression.",
            brief["identity"],
            brief["build"],
            brief["wardrobe"],
            "Stand facing the camera, weight evenly distributed, arms slightly clear of the waist, hands and feet visible. Relaxed shoulders, head level. Plain light grey background, even soft daylight. One vertical frame, hair to soles with clear margins. Level 70 mm lens at mid-height. No text or insets.",
        ]
    )
    if build_first:
        prompt = "\n\n".join(
            [
                "Photograph one full-length fictional adult for a 3D body and garment fit study. The specified body silhouette is the primary design requirement.",
                brief["build"],
                brief["wardrobe"],
                "Use the supplied headshot for facial likeness and hair only. Design the entire physique below the jaw independently according to the fit description above. Match face and body skin tone.",
                brief["identity"],
                "Standing relaxed and facing directly forward, arms angled out 12 degrees with visible grey space from waist and hips, fingers loose, feet hip-width apart. Eye contact. Complete figure including all fingers, hair and soles with narrow margins. Camera level at waist height with 85 mm portrait lens. Light grey studio, soft diffuse light. Crisp natural photographic detail. Single vertical photo, no writing or graphics.",
            ]
        )
    return dict(
        subject=brief["subject"],
        role=brief["slot"],
        model=capture.MODEL,
        config=dict(
            type="image", mime_type="image/png", image_size="2K", aspect_ratio="9:16"
        ),
        thinking="high",
        prompt=prompt,
        parent=brief["portrait"],
        input=brief["portrait"],
        calls=1,
        retries=0,
        forecastUSD=0.18,
        attempt="first",
    ), image


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("brief", type=Path)
    cli.add_argument("--submit", metavar="PIN")
    args = cli.parse_args()
    data, image = plan(json.loads(args.brief.read_bytes()))
    pin = capture.digest(json.dumps(data, sort_keys=True).encode())
    if not args.submit:
        print(json.dumps(dict(data, pin=pin), indent=2))
    elif args.submit == pin:
        capture.send(
            capture.BANK / "inputs" / data["subject"] / data["role"] / "first",
            data,
            image,
        )
    else:
        raise ValueError("Plan changed")
