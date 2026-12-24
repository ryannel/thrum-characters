"""Cross-check each edit against its actual front expression and the original smile."""

from functools import lru_cache
import numpy as np
from cache100 import verify, valid, write, read, folder
from portraits import capture, model
from inspection.records import checksum
from inspection.expression_guard import Face, response
from inspection.sam import stamp
from correspond import BASE
from vowels102 import baseline


def face(marks, scores, size):
    return Face(marks[:, :2] * size - 0.5, scores)


@lru_cache(maxsize=32)
def single(tag):
    f = capture(tag)
    scores = {k: float(v) for k, v in zip(f["names"], f["scores"], strict=True)}
    return face(f["marks"], scores, verify(tag)["size"])


def split(rgb):
    from harness.observe import FACE, WEIGHTS
    import mediapipe as mp

    root = BASE / "sheet_landmarks"
    root.mkdir(exist_ok=True)
    file = root / (stamp(rgb) + ".json")
    if not file.exists():
        picture = mp.Image(
            image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)
        )
        r = model().detect(picture)
        record = dict(source=stamp(rgb), version=mp.__version__, model=WEIGHTS[FACE])
        if r.face_landmarks:
            record.update(
                marks=[[float(j.x), float(j.y)] for j in r.face_landmarks[0]],
                scores={s.category_name: float(s.score) for s in r.face_blendshapes[0]},
            )
        write(file, record)
    info = read(file)
    if (
        info["model"] != WEIGHTS[FACE]
        or info["source"] != stamp(rgb)
        or info["version"] != mp.__version__
    ):
        raise ValueError("Check sheet features")
    if "marks" not in info:
        return None
    return face(np.array(info["marks"]), info["scores"], rgb.shape[1::-1])


def action(case, kind, key, image):
    actor, g, k = case
    _, anchor = baseline(*case)
    if actor == "nessa":
        front = ["clear", "actsmile", dict(aa="actaa", ee="faceee")[g]]
        neutral = "c" + k
    else:
        front = [actor + "_" + s + "_front" for s in ("anchor", "smile", g)]
        neutral = actor + "_anchor_turn"
    test = split(image) if kind == "pair" else single(key)
    if test is None:
        return dict(state="weak")
    report = response(
        [single(n) for n in front], (single(neutral), single(anchor), test)
    )
    report["references"] = {n: verify(n)["sha"] for n in front + [neutral, anchor]}
    return report
