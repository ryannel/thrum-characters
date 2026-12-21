"""One portrait-led, clothed character proposal. Plan by default, never retry."""

import argparse
import json
import re
from pathlib import Path
import capture


def plan(brief, size="2K"):
    name, role = brief["subject"], brief["role"]
    if (
        not re.fullmatch("[a-z]+", name)
        or not re.fullmatch("fieldlook[0-9]*", role)
        or name in ("sanaa", "lev")
    ):
        raise ValueError("Use a fresh development look slot")
    image = (capture.ROOT / "sources" / name / "concept.png").read_bytes()
    if capture.digest(image) != brief["portrait"]:
        raise ValueError("Portrait changed")
    prompt = "\n\n".join(
        [
            "Create a single highly photorealistic full-length character portrait for a grounded narrative video game. The attached portrait is the definitive face of this fictional adult. Extend the shot to show this exact person in her world, as if photographed on location with the same camera. Her identity and the photographic detail in her face are the highest priority.",
            brief["identity"],
            brief["brief"],
            brief["wardrobe"],
            brief["setting"],
            "One vertical frame, one person. Fill about 92 percent of the image height from the top of the hair to the soles. Show the complete silhouette with clear room above the curls and below the boots. A natural 70 mm portrait perspective from chest height, level lens. Crisp focal detail from face to boots, natural fine skin texture and individual curls at full resolution. No face inset, text, labels, logos or borders.",
        ]
    )
    return dict(
        subject=name,
        role=role,
        model=capture.MODEL,
        config=dict(
            type="image", mime_type="image/png", image_size=size, aspect_ratio="9:16"
        ),
        thinking="high",
        prompt=prompt,
        parent=brief["portrait"],
        input=brief["portrait"],
        calls=1,
        retries=0,
        forecastUSD=0.5 if size == "8K" else 0.18,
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
