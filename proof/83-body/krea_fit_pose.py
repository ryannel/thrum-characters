"""An OpenPose-format drawing of the project Open hands pose, without surfaces."""

from functools import lru_cache
import colorsys
import cv2
import numpy as np
from h3_pose_study import body, POSES, joints, scene, source, DIGITS
from krea_open import VIEWS

TURN = ("rightquarter", "right", "backright", "rear")

# COCO 18-point order. Left/right here are the subject's own sides.
LIMBS = (
    (1, 2),
    (1, 5),
    (2, 3),
    (3, 4),
    (5, 6),
    (6, 7),
    (1, 8),
    (8, 9),
    (9, 10),
    (1, 11),
    (11, 12),
    (12, 13),
    (1, 0),
    (0, 14),
    (14, 16),
    (0, 15),
    (15, 17),
)


def colour(i, n=18, strength=1):
    return tuple(round(255 * strength * q) for q in colorsys.hsv_to_rgb(i / n, 1, 1))


@lru_cache(maxsize=12)
def points(view, width, raise_by=0):
    if view.startswith("reach"):
        # Rotate both shoulders on the rig before projection. Keep the original
        # framing and hand articulation so only the arms move in the drawing.
        return points(view[5:], width, 8)
    if view.startswith("close"):
        # 45 degrees with stance narrowed and the weight distributed evenly.
        subject = view[5:]
        if subject not in ("quarter", "rightquarter"):
            raise ValueError("Check diagonal stance")
        src, hands = points("lenslong" + subject, width, raise_by)
        p = src.copy()
        for i, j, scale in [(9, 12, 0.78), (10, 13, 0.56)]:
            center = (p[i, 0] + p[j, 0]) / 2
            p[[i, j], 0] = center + scale * (p[[i, j], 0] - center)
        # Give both feet a stronger ground-plane cue, without changing yaw.
        sign = 1 if subject == "quarter" else -1
        p[[10, 13], 1] += np.array([-0.025, 0.008])[::sign] * width
        p[[9, 12], 1] += np.array([-0.013, 0.004])[::sign] * width
        offset = width * 0.54 if sign == 1 else width * 0.46
        delta = np.array([offset - src[1, 0], 0.0, 0.0])
        return p + delta, [h + delta for h in hands]
    if view.startswith("lens"):
        # A level perspective camera adds the near/far foot offset that the
        # orthographic front diagonal lacked. Keep the same 45-degree yaw.
        subject = view[4:]
        if subject.removeprefix("long") not in ("quarter", "rightquarter"):
            raise ValueError("Check 45-degree camera")
        xyz, hands = points(subject, width, raise_by)
        pivot = np.array([xyz[1, 0], 0.75 * width])

        def perspective(q):
            out = q.copy()
            scale = 0.96 / (1.0 - (q[:, 2:3] - xyz[1, 2]) / 43.0)
            out[:, :2] = pivot + (q[:, :2] - pivot) * scale
            return out

        return perspective(xyz), [perspective(hand) for hand in hands]
    if view.startswith("long"):
        # Longer legs without changing the research pose of the hands or feet.
        # The pelvis moves up 3% of the frame. Move the knees half as far.
        xyz, hands = points(view[4:], width, raise_by)
        p = xyz.copy()
        p[[8, 11], 1] -= width * 0.045
        p[[9, 12], 1] -= width * 0.0225
        return p, hands
    # One natural pose and focal distance for independent tilt tests.
    gentle = view.startswith("gentle")
    view = view.removeprefix("gentle")
    free = view.startswith("free")
    view = view.removeprefix("free")
    still = view.startswith("still")
    if free and not still:
        raise ValueError("Check guide type")
    if still:
        view = view[5:]
        if view not in VIEWS or raise_by:
            raise ValueError("Check body turn")
    standing = view.startswith("rest")
    if standing:
        view = view[4:]
        if view not in TURN or raise_by:
            raise ValueError("Check relaxed observation")
    args = ["relaxed", -30, -37, 10, 2] if standing or still else list(POSES["open"])
    if free:
        args = ["relaxed", -18, -40, 10, 2]
    xyz, _ = body(*args)
    args[1] += raise_by
    tx = joints(*args)
    j = source()[2]
    if gentle and (not free or not view.startswith("low")):
        raise ValueError("Check upward diagonal")
    camera = (VIEWS[view][0], -45) if gentle else VIEWS[view]
    cam, *_ = scene(xyz, camera, width)

    def joint(k, end=0):
        mat, off = tx[k]
        return mat @ j[k][end] + off

    skeleton = [[0, 6.968, 1.58], (joint("RightArm") + joint("LeftArm")) / 2]
    for chain in [("Arm", "ForeArm", "Hand"), ("UpLeg", "Leg", "Foot")]:
        for side in ["Right", "Left"]:
            skeleton.extend(joint(side + k) for k in chain)
    skeleton.extend(
        [
            [-0.31, 7.284, 1.28],
            [0.31, 7.284, 1.28],
            [-0.784, 7.081, 0.47],
            [0.784, 7.081, 0.47],
        ]
    )
    hands = []
    for side in ["Right", "Left"]:
        hand = side + "Hand"
        pts = [joint(hand)]
        for d in DIGITS:
            pts.extend(joint(hand + d + k) for k in "123")
            pts.append(joint(hand + d + "3", 1))
        hands.append(pts)
    if still:
        # Fit the projected surface bounds once. Never send surface pixels.
        center = np.array([width / 2, width * 0.75])
        distance = 48.0
        depth = cam.project(xyz)[:, 2]
        pivot = (depth.max() + depth.min()) / 2

        def perspective(q):
            p = cam.project(np.asarray(q))
            p[:, :2] = (p[:, :2] - center) / (1.0 - (p[:, 2:3] - pivot) / distance)
            return p

        ref = perspective(xyz)[:, :2]
        stretch = np.min((center * 1.77) / np.ptp(ref, axis=0))
        offset = (ref.min(0) + ref.max(0)) / 2

        def projected(q):
            p = perspective(q)
            p[:, :2] = center + stretch * (p[:, :2] - offset)
            return p

        return projected(skeleton), [projected(q) for q in hands]
    if standing:
        # Narrow the base and let both hands fall beside the legs. Use one
        # focal distance for every view and keep the floor in perspective.
        xyz = np.asarray(skeleton)
        xyz[[9, 12], 0] *= 0.73
        xyz[[10, 13], 0] *= 0.52
        xyz[[8, 11], 1] += 0.40
        xyz[[9, 12], 1] += 0.20
        pivot = cam.project(xyz)[1]

        def lens(points):
            projected = cam.project(np.asarray(points))
            scale = 0.975 / (1.0 - (projected[:, 2:3] - pivot[2]) / 42)
            center = np.array([width / 2, width * 0.75])
            projected[:, :2] = (
                center + (projected[:, :2] - [pivot[0], center[1]]) * scale
            )
            return projected

        return lens(xyz), [lens(p) for p in hands]
    return cam.project(np.array(skeleton)), [cam.project(np.array(p)) for p in hands]


@lru_cache(maxsize=12)
def drawing(view, width=832):
    if view == "restsmall":
        if width != 1344:
            raise ValueError("Check reduced layout")
        # Match the diffusion canvas to the pose adapter's reference grid.
        original = np.frombuffer(drawing("restsheet", 1792), np.uint8)
        reduced = cv2.resize(
            cv2.imdecode(original, cv2.IMREAD_COLOR),
            (1344, 768),
            interpolation=cv2.INTER_AREA,
        )
        ok, data = cv2.imencode(".png", reduced)
        if not ok:
            raise ValueError("Check reduced sheet")
        return data.tobytes()
    if view == "restsheet":
        if width != 1792:
            raise ValueError("Check four-view drawing width")
        tiles = []
        for side in TURN:
            raw = drawing("rest" + side, 832)
            large = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            panel = cv2.resize(large, (682, 1024), interpolation=cv2.INTER_AREA)
            if panel[:, :117].any() or panel[:, -117:].any():
                raise ValueError("Check hand clearance")
            tiles.append(panel[:, 117:-117])
        ok, data = cv2.imencode(".png", np.concatenate(tiles, axis=1))
        if not ok:
            raise ValueError("Check sheet")
        return data.tobytes()
    pts, hands = points(view, width)
    im = np.zeros((width * 3 // 2, width, 3), np.uint8)

    def xy(q):
        return tuple(np.rint(q[:2]).astype(int).tolist())

    # DWPose is usually drawn at a shorter dimension of 512, then enlarged.
    radius = round(4 * width / 512)
    skip = {
        "profile": {14, 16},
        "right": {15, 17},
        "rear": {0, 14, 15, 16, 17},
        "quarter": {16},
        "rightquarter": {17},
        "backleft": {0, 14, 15, 16, 17},
        "backright": {0, 14, 15, 16, 17},
        "topright": {0, 14, 15, 16, 17},
        "topleft": {0, 14, 15, 16, 17},
        "lowright": {17},
        "lowleft": {16},
    }.get(
        view.removeprefix("still")
        .removeprefix("rest")
        .removeprefix("reach")
        .removeprefix("close")
        .removeprefix("lens")
        .removeprefix("long"),
        set(),
    )

    def sort_key(pair):
        a, b = pair[1]
        return pts[a, 2] + pts[b, 2]

    for i, (a, b) in sorted(enumerate(LIMBS), key=sort_key):
        if a in skip or b in skip:
            continue
        mid = xy((pts[a] + pts[b]) / 2)
        dx, dy = (pts[a] - pts[b])[:2]
        cv2.ellipse(
            im,
            mid,
            (round(np.hypot(dx, dy) / 2), radius),
            np.degrees(np.arctan2(dy, dx)),
            0,
            360,
            colour(i, strength=0.6),
            -1,
            cv2.LINE_AA,
        )
    for i in np.argsort(pts[:, 2]):
        if i not in skip:
            cv2.circle(im, xy(pts[i]), radius, colour(int(i)), -1, cv2.LINE_AA)
    for hand in sorted(hands, key=lambda p: p[0, 2]):
        for i in range(20):
            j = 0 if i % 4 == 0 else i
            cv2.line(
                im,
                xy(hand[j]),
                xy(hand[i + 1]),
                colour(i, 20),
                round(2 * width / 512),
                cv2.LINE_AA,
            )
        for p in hand:
            cv2.circle(im, xy(p), round(3 * width / 512), (0, 0, 255), -1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".png", im[:, :, ::-1])
    if not ok:
        raise ValueError("Check pose encoding")
    return encoded.tobytes()
