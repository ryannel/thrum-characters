"""Evaluate the project's Open Hands pose at the selected ten camera positions."""

from krea_fit_depth import VIEWS
from krea_real_frame import photo


def posed(view, write, who="d", seed=707, style=1, **kw):
    if who not in ("d", "b", "c"):
        raise ValueError(who)
    yaw, tilt = VIEWS[view]
    side = "right" if yaw < 0 else "left"
    g = photo("open" + who, view, write, words=0, seed=seed, **kw)
    person = (
        "An athletic woman aged thirty-six with deep brown skin and short tightly curled black hair."
        if who == "b"
        else "An adult woman aged twenty-two from Northern Ireland, fit and curvy with fair freckled skin, copper hair tied in a bun."
    )
    pose = "Standing straight, feet apart, arms held diagonally out to each side, elbows gently bent, palms open facing forward and fingers spread."
    wear = "Fully dressed in a fitted opaque teal short-sleeve crewneck jersey T-shirt down to her waist and fitted matching mid-thigh bike shorts. Bare feet."
    simple = "A single head to toe studio scan photograph. Soft even illumination from all sides on a plain light grey studio background. Natural skin texture."
    angle = {
        0: "Front view, facing directly towards the camera.",
        45: f"Front three-quarter view facing {side}. Her full face is turned forty-five degrees toward the {side}, exactly aligned with her shoulders and hips. She is looking out of the picture to the {side}, towards the distant horizon. The far eye is partly hidden by her nose.",
        90: f"Exact side profile facing {side}, all of her features pointing horizontally towards the {side}. One eye and one ear visible.",
        135: f"Seen diagonally from behind looking steeply down on her crown, back, shoulders and heels. She faces away to the {side}. Only the back of her head is visible.",
        180: "Seen from exactly behind. Her back, the back of her head and both heels face the camera.",
    }[abs(yaw)]
    if not tilt:
        angle += " Level camera at hip height."
    if tilt < 0:
        angle = f"Low front three-quarter view from beneath a transparent glass floor. Looking steeply up past her soles and open palms to the front of her shirt, her throat, the underside of her jaw and her nostrils. She is facing {side}, chin level and eyes on the distant horizon to the {side}."
        if style == 2:
            angle = f"Front three-quarter view facing {side}, worm's eye view looking up from below. The soles of her feet are nearest the camera. We see her chin from underneath and the tip of her nose as she gazes straight ahead, high above the camera."
        if style == 3:
            angle = f"Front three-quarter facing {side}, camera far below, looking up at the soles of her feet, underside of her hands and chin. Her face is at the top of the frame, her eyes looking far to the {side}."
    if abs(yaw) == 45 and not tilt and style == 2:
        angle = f"Her torso is seen from the front at an angle and her face is in near profile pointing to the {side}. Her eyes are looking off-frame towards the {side}. Her chin is parallel to the floor."
    if abs(yaw) == 45 and not tilt and style == 3:
        angle = f"Front three-quarter view facing {side}, her nose pointing to the {side}. The tip of her nose almost touches the outline of her far cheek. She stares intently at a mark on the wall across the room to the {side}, at her eye height."
    features = (
        ""
        if tilt or abs(yaw) >= 90
        else (
            "High cheekbones, broad nose."
            if who == "b"
            else "Soft round cheeks, straight nose, full pink lips and emerald green eyes."
        )
    )
    g["positive"]["inputs"]["text"] = " ".join(
        filter(None, [person, angle, wear, pose, features, simple])
    )
    return g


def trials(tag, write):
    if tag == "openpilot":
        return {
            "oa": posed("rightquarter", write),
            "ob": posed("lowright", write),
            "oc": posed("front", write),
            "od": posed("lowright", write, style=2),
            "oe": posed("rightquarter", write, style=2),
            "of": posed("quarter", write, "b", style=2),
            "og": posed("lowleft", write, "b", style=2),
        }
    raise ValueError(tag)
