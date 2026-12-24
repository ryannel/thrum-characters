"""Plan only. Immutable, clothed whole-body trials and synthetic expression fixtures.

The skeleton is only for directing the pose. The estimator never reads a
generated body surface or material from the rig. All observations still need
independent angle, placement and visibility checks before use.
"""

import argparse
from cache100 import verify, read, folder, pin, valid
from edit import edit
from original import plan, krea
import body_guides as guides

MOTION = (1792, 2688)
HEAD = (1536, 1920)
WARDROBE = "She wears one opaque cobalt blue sleeveless athletic unitard with a high round neck and short legs. A plain matte fitted one-piece sports suit fully covering her chest, torso, hips and seat down to her upper thighs. Bare arms, lower legs and feet."
ROOM = "Her whole head, all the fingers and both feet in frame. A long lens at waist height. Soft broad studio daylight on real skin, natural local variations in texture. Plain light grey seamless background and floor."
MOVEMENT = {
    "stand": "Relaxed straight A stance, both arms straight out to the sides at thirty degrees from vertical. Her palms face forward, fingers spread, feet parallel and about a foot apart, head level.",
    "reach": "Both feet planted. Her torso turns as she reaches her own left arm out to the side and slightly forward, her left wrist higher than her shoulder. Her head turns towards the raised hand. Her right arm angles downwards.",
    "bend": "A half squat. Both knees bent deeply, both heels flat on the floor, hips sitting back, torso inclined slightly forward. Elbows bent with the forearms extending forwards, palms up. Keep space above the head as shown.",
}
BEARING = {
    "front": "Front camera, looking squarely at her feet.",
    "side": "Right profile camera, looking at her right side. Feet point towards image right.",
    "back": "Straight rear camera. See the back of her head, her back and both heels.",
    "turn": "Three-quarter view of her right side from the front. Feet point diagonally towards image right.",
    "check": "Three-quarter view of her left side from the front. Feet point diagonally towards image left.",
}
# These are unnamed, generated adults for testing the measurement method.
# Never select a different seed or tune thresholds after seeing the blind fixture.
SUBJECTS = {
    "fixturea": (
        "a twenty-nine-year-old man with warm dark brown skin, a smoothly shaved head, wide cheekbones, deep brown eyes and a broad face",
        1361,
    ),
    "fixtureb": (
        "a fifty-eight-year-old woman with grey eyes, fair skin, a long narrow face, deep smile lines and short silver hair brushed back",
        5213,
    ),
    "fixturec": (
        "a forty-two-year-old man with copper brown skin, a shaved head, dark eyes, pronounced brows, a square jaw and slight beard shadow",
        8927,
    ),
}
BLIND = "fixturec"
ACTIONS = {
    "smile": "A spontaneous broad joyful smile with teeth showing, cheeks lifting and the eyes crinkling.",
    "aa": "Saying a long open ah vowel. The jaw is lowered with the upper and lower teeth apart, the tongue low in the mouth. The rest of the face is at ease.",
    "brow": "Raising both eyebrows high in surprise. Eyes open a little wider. Lips gently closed as before.",
}
ANCHOR = "anchor"
ANGLES = ("front", "turn")


def motion(state, view):
    if state not in MOVEMENT or view not in BEARING:
        raise ValueError((state, view))
    return valid("motion_" + state + "_" + view)


def strict():
    from turn100 import camera

    # Fallback if the diagram left the far arm visible in profile.
    text = " ".join(
        [
            "Take another photograph of the adult athlete in <Picture 1> in this exact same rigid A stance from a different camera.",
            camera("right"),
            "Keep her head facing exactly the same way as the toes. Both straight arms reach out towards and away from the viewer, the far hand and foot are wholly hidden behind the near hand and foot. Preserve her body proportions, age, features, hairless head and blue outfit.",
            WARDROBE,
            ROOM,
        ]
    )
    return edit(
        "motion_strict_side", text, [motion("stand", "front")], MOTION, seed=423
    )


def planted(view):
    """Use a successful lateral photograph as a second source of joint articulation."""
    if view not in ("front", "back", "turn"):
        raise ValueError(view)
    sources = [
        guides.key("bend", view),
        selected("stand", view),
        motion("bend", "side"),
    ]
    bearing = {
        "front": "squarely in front of her, facing the viewer",
        "back": "directly behind her, both heels seen from behind",
        "turn": "forty-five degrees towards her right side with her toes pointing diagonally to image right",
    }[view]
    text = " ".join(
        [
            "A single full-length reference photograph of the adult athlete from <Picture 2> doing the same half squat as <Picture 3>. The camera is "
            + bearing
            + ".",
            "<Picture 1> shows the exact target viewpoint and pose. Match this camera, framing and the positions of shoulders, elbows, wrists, knees and ankles.",
            "Both shins parallel, knees only a little wider than her hips, each knee directly over the toes. Both feet parallel and flat on the floor, her full weight on both heels. Heels pressed to the ground.",
            "She bends her knees and sits back, keeping her hands open with the palms up, elbows bent as in <Picture 3>. Keep her same body, bald head and same blue sports suit as <Picture 2>.",
            WARDROBE,
            ROOM,
        ]
    )
    return edit("motion_planted_" + view, text, sources, MOTION, seed=423)


def reverse():
    text = " ".join(
        [
            "Rotate only the camera 180 degrees around this adult woman in <Picture 1>. Show her from directly behind in exactly the same half squat.",
            "The camera sees the back of her head, her back and both heels. Her knees stay sharply bent, as in the original. Her torso leans forward. Her hips sit low, behind her feet. The forearms reach away from the viewer, the hands are hidden beyond the elbows.",
            "Keep both heels planted, feet parallel. Preserve the same hairless head, body proportions, blue sports suit, framing and studio light.",
            WARDROBE,
            "Her full height in frame, empty wall above the head. Plain light grey seamless background and floor.",
        ]
    )
    return edit("motion_reverse_back", text, ["motion_planted_front"], MOTION, seed=423)


def selected(state, view):
    return (
        "motion_strict_side"
        if (state, view) == ("stand", "side")
        else motion(state, view)
    )


def body(state, view):
    diagram = guides.key(state, view)
    meta = read(pin(diagram))
    if (meta["state"], meta["view"], meta["frame"], meta["yaw"]) != (
        state,
        view,
        guides.FRAMES[state],
        guides.ANGLES[view],
    ):
        raise ValueError("Check guide")
    hero = state == "stand" and view == "front"
    sources = (
        [diagram, "oneturn", "clear"]
        if hero
        else [diagram, selected("stand", "front" if state == "stand" else view)]
    )
    identity = (
        "Use the exact natural proportions and body shape from <Picture 2>. <Picture 3> specifies her exact face and completely hairless head."
        if hero
        else "Keep her precise body shape and proportions, limb lengths, head, facial identity, skin and blue outfit from <Picture 2>."
    )
    text = " ".join(
        [
            "Replace the grey mannequin in <Picture 1> with the thirty-six-year-old woman from <Picture 2> in a single unretouched full-length photograph.",
            "Match the pose, joint positions, foreshortening, camera and framing of <Picture 1> precisely.",
            BEARING[view],
            MOVEMENT[state],
            identity,
            "Smooth bald scalp, bare brow ridges, no hair.",
            WARDROBE,
            ROOM,
        ]
    )
    return edit(motion(state, view), text, sources, MOTION, seed=12345)


def face(subject, action, angle):
    if (
        subject not in SUBJECTS
        or action not in (ANCHOR, *ACTIONS)
        or angle not in ANGLES
    ):
        raise ValueError((subject, action, angle))
    return valid(subject + "_" + action + "_" + angle)


def portrait(subject, action, angle):
    who, seed = SUBJECTS[subject]
    name = face(subject, action, angle)
    front = face(subject, ANCHOR, "front")
    if name == front:
        prompt = (
            f"Head and shoulders studio portrait of {who} in a charcoal crew neck T-shirt. "
            "Direct frontal view, shoulders square to a level 85 mm lens, chin level and gaze into the camera. "
            "Calm resting expression, lips gently closed. Entire head in frame from the crown to the collar. "
            "Soft light from a broad window to camera left. Plain grey wall. Natural unretouched skin texture with visible pores and fine lines. Colour photograph."
        )
        return plan(name, "krea", krea(prompt, HEAD, seed, 12), prompt, HEAD)
    if action == ANCHOR:
        text = "Change the camera angle on the portrait of this adult in <Picture 1> to a forty-five degree three-quarter view. The whole head and shoulders face image right. Both eyes still visible with one visible ear. The gaze is straight ahead in the direction the nose points. Keep the relaxed neutral expression with the lips gently closed."
        pics = [front]
    elif angle == "front":
        text = (
            "Change only the expression of this adult in <Picture 1>. "
            + ACTIONS[action]
            + " Preserve the exact head position, orientation and gaze."
        )
        pics = [front]
    else:
        text = (
            "Use the exact camera, head angle, gaze direction and framing of <Picture 1>. The same adult is performing the expression from <Picture 2>. Match that expression precisely throughout the face. "
            + ACTIONS[action]
        )
        pics = [face(subject, ANCHOR, angle), face(subject, action, "front")]
    text += " Keep the original identity, age, features, skin colour and fine details including wrinkles and pores. Keep the T-shirt, light and backdrop. Unretouched photograph."
    return edit(name, text, pics, HEAD, seed=12345)


def batches():
    return {
        "originals": [(s, ANCHOR, "front") for s in SUBJECTS],
        "base": [("stand", "front")],
        "profile": [("strict",)],
        "plant": [("plant", "front")],
        "plantrear": [("plant", "back")],
        "reverse": [("reverse",)],
        "bearings": [("stand", v) for v in BEARING if v != "front"],
        "perform": [(state, v) for state in ("reach", "bend") for v in BEARING],
        "faces": [
            (s, a, "turn" if a == ANCHOR else "front")
            for a in (ANCHOR, *ACTIONS)
            for s in SUBJECTS
        ],
        "rotations": [(s, a, "turn") for a in ACTIONS for s in SUBJECTS],
    }


def jobs(batch):
    result = []
    for row in batches()[batch]:
        if row == ("reverse",):
            result.append(reverse())
        elif row[0] == "plant":
            result.append(planted(row[1]))
        elif row == ("strict",):
            result.append(strict())
        elif len(row) == 2:
            result.append(body(*row))
        else:
            result.append(portrait(*row))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batches", nargs="+", choices=list(batches()))
    args = cli.parse_args()
    for b in args.batches:
        print(" ".join(jobs(b)))
