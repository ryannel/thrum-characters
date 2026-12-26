"""Read the pinned media-lab originals locally. No network or generation."""

from krea import graph, HOME, json, digest

archive = HOME / "research"
PINS = {
    "manifest.json": "38e176749febb1fa8868c97068ae00d49f2f1df839e7d4276afe624c9222c154",
    "hs-front-09.json": "2c4a342523b8bcceaeef6a39e1a3af27652e7a131bfeba720267f18dbd0fd6ae",
}


def archived(name):
    """Geometry tests can import the camera helpers without a private image archive."""
    path = archive / name
    if not path.is_file() or digest(path) != PINS[name]:
        raise ValueError(
            f"Restore media-lab {name} at e7d006f8693d1c4ff3f399f59c155e5f07781137"
        )
    return json.loads(path.read_bytes())


def a8_text():
    return archived("manifest.json")[7]["prompt"]


def text(name, prompt, seed=707, w=1024, h=1792, mode="plain", angle=0, **kw):
    graph(
        name,
        angle,
        mode,
        height=h,
        width=w,
        prompt=prompt,
        seed=seed,
        steps=12,
        wan=True,
        **kw,
    )


if __name__ == "__main__":
    source = archived("manifest.json")
    original = archived("hs-front-09.json")
    f = original["framings"][0]
    first = f["lead"] + " " + original["variants"][0]["text"] + f["tail"]
    text("early", first, 42204, 1024, 1280)
    for name, i in [("hero", 0), ("gym", 31), ("side", 3)]:
        row = source[i]
        text(name, row["prompt"], row["seed"], *map(int, row["size"].split("x")))

# Retain A1's identity paragraph and C11's camera language. For the back,
# exclude facial cues that compete with the specified view.
directions = {
    0: "She stands squarely facing the camera, looking into the lens.",
    45: "Her whole body and head are rotated forty-five degrees toward the left-hand side of the frame. She looks straight ahead in the direction she faces.",
    90: "Her whole body and head are turned a full ninety degrees to face the left-hand side of the frame, a strict side profile facing left, only her left eye visible.",
    135: "Seen from behind at a three-quarter angle, facing away to the left, her face hidden.",
    180: "She has her back fully to the camera, facing away. Her face is completely hidden and she does not look back.",
}


def studio(angle):
    identity = archived("manifest.json")[0]["prompt"].split("unretouched. ", 1)[1]
    if angle > 90:
        identity = "Dark brown hair, not black, cut in a messy chin-length bob, tousled and slightly wavy, with a few flyaway strands. Pale Irish complexion with fine freckles."
    return (
        "Full-length photograph of a woman of twenty-two wearing a fitted opaque navy blue athletic one-piece swimsuit, standing barefoot in a light grey studio in soft even daylight, the camera at her hip height and perfectly level, lens horizontal, not tilted. "
        + directions[angle]
        + " She stands upright with her straight arms held diagonally out from her hips in a low A pose, fingers spread, feet planted shoulder width apart. Her whole body from the top of her head to her feet is inside the frame, with floor beneath both feet. An athletic, curvy build with toned arms, full bust, a small waist, strong wide hips and long legs. Shot on a Canon EOS R5 with an 85mm lens on Kodak Portra 400, distinct film grain texture, unretouched. "
        + identity
    )


if __name__ == "__main__":
    for angle in directions:
        text(f"ciara{angle}", studio(angle))

    text("large", studio(0), w=1792, h=3136)
