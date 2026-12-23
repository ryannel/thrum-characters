"""Decode the movie rather than trusting the renderer's input sequence."""

from pathlib import Path
import cv2, numpy as np, sys

for name in sys.argv[1:]:
    root = Path(".cache/shape85") / name
    video = cv2.VideoCapture(str(root / "take.mp4"))
    assert video.get(cv2.CAP_PROP_FPS) == 24
    frames = []
    for i in range(168):
        ok, im = video.read()
        if not ok:
            raise ValueError((name, i))
        if i in (
            0,
            10,
            20,
            30,
            40,
            50,
            59,
            68,
            76,
            84,
            93,
            101,
            110,
            117,
            127,
            137,
            147,
            167,
        ):
            frames.append(cv2.resize(im, (160, 180), interpolation=cv2.INTER_AREA))
    assert not video.read()[0]
    cv2.imwrite(
        str(root / "film.jpg"),
        np.vstack([np.hstack(frames[i : i + 6]) for i in range(0, 18, 6)]),
    )
