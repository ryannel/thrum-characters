"""Audit manually read low angles and local illumination. No reference synthesis."""

from zipfile import ZipFile, ZipInfo
import cv2
import numpy as np
from PIL import Image

from krea_camera import CAMERAS
from krea_fiducials import LABELS, fit
from krea_flash_proof import rgb, RUNS, GUARDED, TURNS
from krea_heads import blocks
from krea_landmarks import camera, CHECK
from krea_latent_review import path, gallery
from krea_latent_run import ROOT
from krea_repeat import VIEWS10
from krea_review import digest, bank
from krea_seed_checks import guard, overlay
from krea_seed_export import verify_archive
from krea_switch import FIRST
from krea_trial import link


# At each exposure, record only the visible features before using triangulation.
TRACES = {
    "photone": {
        "front": [
            [294, 486],
            [471, 486],
            [259, 490],
            [338, 496],
            [428, 496],
            [507, 490],
            [354, 604],
            [406, 606],
            [301, 672],
            [469, 672],
        ],
        "quarter": [
            [161.5, 486],
            [286, 486],
            None,
            [190, 493],
            [254, 495],
            [320, 489],
            None,
            [194, 607],
            None,
            [287, 675],
        ],
        "rightquarter": [
            [481, 486],
            [606, 486],
            [446, 489],
            [511, 496],
            [579, 493],
            None,
            [568, 604],
            None,
            [475, 671],
            None,
        ],
        "lowleft": [
            None,
            [286, 281],
            None,
            None,
            [254, 311],
            [316, 269],
            None,
            [214, 346],
            None,
            [302, 392],
        ],
        "lowright": [
            [480, 279],
            None,
            [449, 268],
            [513, 311],
            None,
            None,
            [567, 364],
            None,
            [473, 406],
            None,
        ],
    },
    "lockone": {
        "front": [
            [294, 486],
            [471, 486],
            [259, 490],
            [338, 496],
            [428, 496],
            [507, 490],
            [357.5, 600],
            [406, 600.5],
            [307, 664],
            [460, 664],
        ],
        "quarter": [
            [161.5, 486],
            [286, 486],
            None,
            [190, 493],
            [254, 495],
            [320, 489],
            None,
            [207, 601],
            None,
            [273, 664],
        ],
        "rightquarter": [
            [481, 486],
            [606, 486],
            [446, 489],
            [511, 496],
            [579, 493],
            None,
            [557, 600],
            None,
            [494, 664],
            None,
        ],
        "lowleft": [
            None,
            [286, 281],
            None,
            None,
            [254, 311],
            [316, 269],
            None,
            [208, 357],
            None,
            [274, 386],
        ],
        "lowright": [
            [480, 279],
            None,
            [449, 268],
            [513, 311],
            None,
            None,
            [558, 358],
            None,
            [494, 386],
            None,
        ],
    },
}


TRACES["redone"] = {
    "front": [
        [294.5, 486.5],
        [470.5, 486],
        [258.5, 489.5],
        [337.5, 495.5],
        [428, 495.5],
        [508, 489],
        [352.5, 607],
        [407.5, 606],
        [301, 660],
        [464.5, 656],
    ],
    "quarter": [
        [161.5, 486.5],
        [285.5, 486.5],
        None,
        [190, 494],
        [254, 495],
        [321, 489],
        None,
        [193, 606.5],
        None,
        [272.5, 656],
    ],
    "rightquarter": [
        [481, 486.5],
        [605, 486],
        [445.5, 489],
        [511.5, 495.5],
        [577.5, 493],
        None,
        [568.5, 601.5],
        None,
        [490.5, 660],
        None,
    ],
    "lowleft": [
        None,
        [286, 280.5],
        None,
        None,
        [254, 311],
        [315.5, 268],
        None,
        [213.5, 345.5],
        None,
        [273.5, 377],
    ],
    "lowright": [
        [480.5, 280],
        None,
        [448, 268],
        [513, 311],
        None,
        None,
        [568, 360],
        None,
        [488, 379.5],
        None,
    ],
}


def lighting(rgb, valid):
    """Estimate a masked log intensity field. No colour data from any other exposure."""
    if (
        rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[-1] != 3
        or valid.dtype != np.bool_
        or valid.shape != rgb.shape[:2]
        or valid.sum() < 256
    ):
        raise ValueError("Check skin sample")
    color = rgb.astype("f") / 255.0
    linear = np.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)
    signal = np.log2(np.maximum(1e-5, linear @ np.float32([0.2126, 0.7152, 0.0722])))
    # Broad field down to ~16 px. Uniform reference luminance of the
    # diagnostic permits cross-view checks, including under the chin.
    field = np.zeros_like(signal)
    for kernel, weight in ((47, 0.70), (13, 0.30)):

        def avg(value):
            return cv2.blur(cv2.blur(value, (kernel, kernel)), (kernel, kernel))

        support = avg(valid.astype("f"))
        mean = avg(signal * valid) / np.maximum(support, 0.0001)
        field += np.where(support > 0.02, mean, signal) * weight
    reference = np.float32(-1.152)
    ev = np.where(valid, field - reference, 0)
    # Store only eligible skin. Preserve RGB ratios and small-scale variation.
    # This cannot distinguish pigmentation from shading.
    normalized = linear * np.power(2.0, -ev)[:, :, None]
    clipped = int(((normalized.max(axis=2) > 1) & valid).sum())
    normalized = normalized.clip(0, 1)
    srgb = np.where(
        normalized <= 0.0031308,
        12.92 * normalized,
        1.055 * normalized ** (1 / 2.4) - 0.055,
    )
    values = np.uint8(np.rint(srgb * 255))
    values[~valid] = 0
    stops = np.where(valid, np.rint(ev * 8192 + 32768).clip(1, 65535), 0).astype(
        np.uint16
    )
    rec = dict(
        pixels=int(valid.sum()),
        clipped=clipped,
        original=blocks(rgb, valid),
        equalized=blocks(values, valid),
        ev=np.percentile(ev[valid], [1, 5, 50, 95, 99]).round(4).tolist(),
    )
    # Blue indicates dimmer skin and orange brighter skin, at +/-0.75 EV.
    warm = np.float32([240, 114, 52])
    cool = np.float32([36, 129, 211])
    signed = np.clip(ev / 0.75, -1.0, 1.0)[:, :, None]
    plot = (1 - abs(signed)) * np.float32([235, 236, 227]) + abs(signed) * np.where(
        signed > 0, warm, cool
    )
    plot[~valid] = [26, 30, 35]
    return dict(
        stops=stops,
        light=plot.round().astype("uint8"),
        skin=np.dstack((values, valid.astype("uint8") * 255)),
    ), rec


def save(name, data):
    if path(name).with_suffix(".sent").exists():
        raise ValueError("Overlaps a photograph")
    im = Image.fromarray(data) if isinstance(data, np.ndarray) else data
    im.save(path(name), compress_level=4)
    return dict(size=list(im.size), photo=digest(path(name)))


def analyze(run, proof):
    marks = TRACES[run]
    points = fit(marks, {v: camera(v, (768, 960)) for v in CHECK})
    observed = {}
    pixel = {}
    buckets = {k: {} for k in ("marks", "stops", "light", "skin")}
    for v, label in zip(CAMERAS, VIEWS10, strict=True):
        name = run + v
        p = path(name)
        if proof["records"][name]["photo"] != digest(p):
            raise ValueError("Check original " + name)
        source = rgb(p)
        masks, stats = lighting(source, guard(v, source))
        if stats["original"] != proof["records"][name]["sample"]["light"]:
            raise ValueError("Changed sampling mask " + name)
        pixel[v] = stats
        if v in marks:
            masks["marks"] = overlay(v, source, marks, points)
        for k, img in masks.items():
            n = run + k + v
            observed[n] = save(n, img)
            buckets[k][label] = n
    keys = {
        k: gallery(run + " " + k, names, observed)
        for k, names in buckets.items()
        if k != "stops"
    }
    raw = proof["keys"][run]
    urls = {v: link(raw, keys["marks"], "Fit", v) for v in ("Low L", "Low R")}
    urls.update(field=link(raw, keys["light"]), samples=link(raw, keys["skin"]))
    return dict(
        views=pixel, keys=keys, urls=urls, marks=marks, low=points, files=observed
    )


TEXT = """Independent checks, 768 x 960. Original photographs are in Orla-Krea-camera-latents.zip.

The marks are hand-read on the raw pixels. Blue-green is observed. Orange
is the predicted point from two or three level cameras. A partly hidden
pupil or pinched nostril is especially ambiguous. The ten-point face list
describes screen left and right on the frontal photo. Blank entries were
excluded. These points cannot prove accurate anatomy.

The light plot uses orange for bright and blue for dark. Display saturates
at +/-0.75 stop around a common -1.152 log2 linear sRGB luminance. The
stops PNG is 16-bit. Zero means no sample. Otherwise subtract 32768 and
divide by 8192. The RGBA files contain interior skin only, adjusted by
that field. Do not treat them as photographs, true albedo or normals.
Eye outlines, nostrils, lips, silhouettes, dark holes and clothing are
deliberately omitted. Pigment and shadows vary together. Lower contrast
is a consequence of this filter, with possible loss of real colour.
"""


def package():
    proof = bank.read(ROOT / "camera-proof.json")
    sets = {run: analyze(run, proof) for run in (RUNS[0], GUARDED[0], TURNS[0])}
    data = bank.encode(
        dict(sets=sets, labels=LABELS, cameras=digest(ROOT / "camera-proof.json"))
    )
    (ROOT / "aperture-proof.json").write_bytes(data)
    dst = FIRST / "Orla-Krea-skin-samples.zip"
    with ZipFile(dst, "w") as z:
        z.writestr(ZipInfo("README.txt"), TEXT.encode())
        z.writestr(ZipInfo("evidence.json"), data)
        for run, group in sets.items():
            for n, r in group["files"].items():
                if digest(path(n)) != r["photo"]:
                    raise ValueError(n)
                z.writestr(ZipInfo(run + "/" + n + ".png"), path(n).read_bytes())
    verify_archive(dst)


if __name__ == "__main__":
    package()
