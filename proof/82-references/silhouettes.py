"""Compare projected widths on the five saved front and profile masks."""

import cv2
import numpy as np
import bank


def span(frame, fraction):
    """Median contiguous centre run over 17 rows, as a percent of visible height."""
    path = bank.REVIEW / frame["images"]["mask"]
    if bank.filehash(path) != path.stem:
        raise ValueError(f"Changed silhouette {path}")
    x, y, w, h = frame["box"]
    mid = x + w // 2
    row = y + round(h * fraction)
    band = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)[row - 8 : row + 9] > 0
    if not band[:, mid].all():
        raise ValueError("Missing centre of torso")
    left = np.argmax(~band[:, :mid][:, ::-1], axis=1)
    right = np.argmax(~band[:, mid:], axis=1)
    if not left.all() or not right.all():
        raise ValueError("Clipped torso")
    return round(float(100 * np.median(left + right) / h), 1)


if __name__ == "__main__":
    sources = bank.read(bank.LOCK)
    print("Asset / height cm / front 36% / side 36% / front 48%")
    for name in ("orla", "arun", "mara", "ivar", "ren"):
        spec = sources[name]["contour"]
        frames = bank.registered(name, "contour", spec)[0]["frames"]
        print(
            name,
            round(spec["height"] * 100),
            span(frames["Front"], 0.36),
            span(frames["Left"], 0.36),
            span(frames["Front"], 0.48),
        )
