"""An offline, calibrated lighting test. These are rendered conditioning inputs.

Use the 606 nose and 707 smile. Keep the same pose. The coarse illumination
input uses only the prior 606 control's measured 16-bit field. No image
supplied by the user or earlier user body references enter any graph.
"""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from krea_camera import CAMERAS, HERE
from krea_flash_guide import field, render, smooth, broad_tone, veil, key, INPUT as OLD
from krea_latent_run import ROOT as PREV
from krea_review import digest, bank
from krea_switch import FIRST

ROOT = FIRST / "fill"
INPUT = ROOT / "inputs"
ANCHOR = "lid63b"
PRIOR = "916ed9de53c2e46394df2e4f81f261aebfb127a3894ae530bb222c15552ee92d"


def features(view, p, normals):
    # Reuse the registered contact with the bare scalp, including the near
    # nostril. Calibrate only the mouth span and the pupil colour to 707.
    x, y, z = p.T
    donor = p.copy()
    mouth = smooth((0.245 - abs(y - 6.65)) / 0.125) * smooth((0.55 - abs(x)) / 0.18)
    donor[:, 0] += x * 0.056 * mouth
    first, w = field(view, donor, normals, 0.73)
    nose, u = field(view, p, normals, 0.61)
    guard = smooth((1.50 - (x / 0.25) ** 2 - ((y - 6.96) / 0.185) ** 2) / 0.87)
    guard *= smooth((z - 0.88) / 0.20)
    return first + (nose - first) * guard[:, None], w + (u - w) * guard


@lru_cache(maxsize=1)
def inputs():
    pin = HERE / "krea-latent.json"
    if digest(pin) != PRIOR:
        raise ValueError("Check prior batch")
    proof = bank.read(PREV / "aperture-proof.json")
    camera = bank.read(PREV / "camera-proof.json")
    if (
        proof["cameras"] != digest(PREV / "camera-proof.json")
        or digest(PREV / "all-receipts.json") != bank.read(pin)["receipts"]
    ):
        raise ValueError("Check registration records")
    return proof["sets"]["lockone"]["files"], camera["inputs"]


def read(view):
    fields, guide = inputs()
    name = "lockonestops" + view
    p = PREV / (name + ".png")
    if digest(p) != fields[name]["photo"]:
        raise ValueError(name)
    with Image.open(p) as raw:
        ev = np.asarray(raw)
    if ev.shape != (960, 768) or ev.dtype != np.uint16:
        raise ValueError("Expected 16-bit measured field")
    angle = OLD / key(view, "guide", 0.64)
    if digest(angle) != guide[angle.name]:
        raise ValueError("Camera changed")
    with Image.open(angle) as raw:
        return ev, np.array(raw)


def compensate(stops):
    """Estimate a smooth log-luminance bias without fitting excluded apertures."""
    valid = stops > 0
    if not valid.any() or stops.ndim != 2 or stops.dtype != np.uint16:
        raise ValueError("Missing or incorrect field")
    offset = (stops.astype("f") - 32768.0) / 8192.0
    # Hold the common median near -1.45 stops. Include part of the mean
    # difference across views. Keep the fine residual out of the input.
    e = np.median(offset[valid])
    offset -= 0.46 * e + 0.54 * (-1.45 + 1.152)
    raw = np.where(valid, offset, 0.0)
    estimate = np.full_like(raw, float(np.median(raw[valid])))
    for size in (177, 89, 43):

        def avg(a):
            return cv2.blur(cv2.blur(a, (size, size)), (size, size))

        support = avg(valid.astype("f"))
        mean = avg(raw) / np.maximum(support, 0.0001)
        estimate += smooth((support - 0.07) / 0.32) * (mean - estimate)
    return np.clip(-estimate, -0.82, 0.82)


def undercoat(base, correction, gain):
    """Control the 3-D guide and optional noise. Preserve the subject edge."""
    start = base["start"]
    if correction.shape != start.shape[:2] or not 0 <= gain <= 1.6:
        raise ValueError("Check gain")
    region = np.any(base["guide"] != 0, axis=2)
    valid = region & (start[:, :, 0] > start[:, :, 2])
    amount = base["edit"].astype("f") / 255.0
    # In the middle of the eyelid and nostril masks keep the original
    # intensity. Inside the rest of the skin predict the inverse response.
    shift = correction * gain * valid * smooth((amount - 0.18) / 0.80)
    signal = (start.astype("f") + 14.025) * np.exp2(shift[:, :, None] / 2.4) - 14.025
    # Separate RGB headroom from correction strength.
    ceiling = np.minimum(1, 247.0 / np.maximum(1, signal.max(2)))
    ceiling = np.where(shift > 0, ceiling, 1.0)
    adjusted = np.uint8(np.rint(np.clip(signal * ceiling[:, :, None], 0, 255)))
    # Protect background and the silhouette to stop stray hair escaping.
    distance = cv2.distanceTransform(region.astype("uint8"), cv2.DIST_L2, 5)
    gate = smooth((distance + 3) / 18.0)
    mask = np.uint8(np.rint(255 * gate * amount))
    mask[~region] = 0
    if np.any(adjusted[~valid] != start[~valid]):
        raise ValueError("Changed background")
    return adjusted, mask


def exterior(guide, edit):
    """Keep the original aperture constraints and taper outside the silhouette."""
    if guide.shape[:2] != edit.shape or edit.dtype != np.uint8:
        raise ValueError("Check guide and aperture mask")
    off = ~np.any(guide != 0, axis=2)
    distance = cv2.distanceTransform(off.astype("uint8"), cv2.DIST_L2, 5)
    return np.uint8(np.rint(edit * smooth((19.0 - distance) / 13.0)))


def fname(v, typ, gain=0.0):
    if typ not in ("start", "edit", "guide", "outer") or v not in CAMERAS:
        raise ValueError(typ)
    return (
        "studyfill"
        + v
        + typ
        + (str(round(gain * 100)) if typ == "start" else "")
        + ".png"
    )


def save(name, array):
    p = INPUT / name
    if not p.exists():
        Image.fromarray(array).save(p)
    with Image.open(p) as raw:
        if not np.array_equal(np.array(raw), array):
            raise ValueError("Changed guide " + p.name)


def prepare(v):
    INPUT.mkdir(exist_ok=True, parents=True)
    raw, guide = read(v)
    data = render(v, True, colour=features, occlusion=veil, surround=broad_tone)
    if not np.array_equal(guide, data["guide"]):
        raise ValueError("Changed pose")
    src = PREV / (ANCHOR + ".png")
    if digest(src) != bank.read(HERE / "krea-latent.json")["originals"][ANCHOR]:
        raise ValueError("Check bare front")
    anchor = INPUT / "studyfillanchor.png"
    if not anchor.exists():
        with anchor.open("xb") as f:
            f.write(src.read_bytes())
    if digest(anchor) != digest(src):
        raise ValueError("Changed anchor")
    save(fname(v, "guide"), guide)
    save(fname(v, "outer"), exterior(guide, data["edit"]))
    corr = compensate(raw)
    for gain in (0.0, 0.65, 1.20):
        result, mask = undercoat(data, corr, gain)
        save(fname(v, "start", gain), result)
        save(fname(v, "edit"), mask)
    print(
        v,
        round(float(corr[raw > 0].min()), 3),
        round(float(corr[raw > 0].max()), 3),
        flush=True,
    )


if __name__ == "__main__":
    for v in CAMERAS:
        prepare(v)
