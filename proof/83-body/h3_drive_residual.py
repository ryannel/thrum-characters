"""Compare measured ranges before fitting any triangles. No local inference."""
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlencode
import numpy as np

from h3_body import HEIGHT, Camera
from depth.rays import interior
from sculpt.sequence import front_camera
from h3_capture_fit import combine, register, resize

# Keep a separate class for unmeasured pixels, including unsupported contours.
COLOURS = np.array([[14, 22, 24], [82, 147, 142], [251, 195, 79], [255, 99, 82]], dtype=np.uint8)


def compare(original, alternative, valid, *, margin=16):
    """Two closed 1 mm intervals can intersect iff their centres differ by at most 2 mm."""
    if (original.shape != alternative.shape or valid.shape != original.shape or valid.dtype != bool
            or original.ndim != 2 or not valid.any()):
        raise ValueError("Both targets must use the same valid camera rays")
    gap = np.abs(original.astype(float) - alternative.astype(float))
    if not np.isfinite(gap[valid]).all():
        raise ValueError("Non-finite depth on a measured ray")
    # Use the actual represented heights. Never round a residual to decide the label.
    conflict = valid & (gap > .002)
    large = valid & (gap > .005)
    core = interior(valid, margin)
    labels = valid.astype("uint8") + conflict + large
    record = dict(valid=int(valid.sum()), over2=int(conflict.sum()), over5=int(large.sum()),
                  medianMm=round(1000*float(np.median(gap[valid])), 4), marginPx=margin,
                  interior=int(core.sum()), interiorOver2=int((core & conflict).sum()),
                  interiorOver5=int((core & large).sum()))
    return record, COLOURS[labels]


def lift(coarse, standard, original):
    """Apply the same measured-neighbour interpolation used in h3_local_relief.resample."""
    shape = original.z.shape
    mass = resize(standard.valid.astype("f"), shape)
    if np.min(mass[original.valid]) <= .48:
        raise ValueError("Check original interpolation support")
    values = resize(np.where(standard.valid, coarse, 0.).astype("f"), shape)
    return np.where(original.valid, values / np.maximum(mass,1e-5), 0.)


def measure(data, standard, original):
    """Use exactly the depth targets of the original stamp and the offset experiment."""
    # Derive both cameras from the exact image bounds. The GLB exporter snaps the
    # pitch and centre independently for each grid, after resizing the photo.
    y,x = np.where(standard.foreground)
    camera = Camera(np.eye(3), np.ptp(y)/HEIGHT, [(x.max()+x.min())*.5, (y.max()+y.min())*.5, 0.])
    if (original.z.shape != tuple(2*k for k in standard.z.shape) or
            standard.camera.record() != front_camera(replace(standard, camera=camera)).camera.record() or
            original.camera.record() != front_camera(replace(original, camera=camera.resample(2))).camera.record()):
        raise ValueError("Check the registered 2× stamp camera")
    check = lift(standard.z, standard, original)
    if not np.array_equal(check[original.valid], original.z[original.valid]):
        raise ValueError("Replayed stamp does not match the original measured heights")
    output = {}
    for count in (1, 4):
        joined = combine([data["pointmap" + str(i)] for i in (0, 2, 1, 3)[:count]])[:, :, 2]
        (k, b), _ = register(joined, standard)
        direct = (resize(joined, original.z.shape).astype(float)*k + b).astype("f")
        aligned = (resize(joined, standard.z.shape).astype(float)*k + b).astype("f")
        matched = lift(aligned, standard, original)
        output[str(count)] = {
            "directGap": compare(original.z, direct, original.valid),
            "matchedGap": compare(original.z, matched, original.valid),
            "pathGap": compare(direct, matched, original.valid)}
    return output


def publish(cache, measured, data, standard, original):
    """Attach diagnostic layers to copies. Keep previous references and approvals stable."""
    from h3_publish import bank
    from h3_closure import read_build

    readings = measure(data, standard, original)
    keys, counts = {}, {}
    sources = set()
    for count, layers in readings.items():
        report = read_build(cache.home, measured["keys"][count])
        frame = report["frames"]["Front"]
        sources.add(frame["source"])
        counts[count] = {}
        for label, (numbers, pixels) in layers.items():
            frame["images"][label] = bank.image(cache, pixels)
            frame["placement"][label] = frame["crop"]
            counts[count][label] = numbers
        report["geometryStudy"]["registration"] = counts[count]
        frame["study"]["prompt"] += (
            " Depth differences use the same measured rays on the front sculpt at an assumed height of 1.71 m. "
            "Direct uses the original fit’s path from 1,024 to 2,046 rows. Matched registers to 1,023 rows first "
            "and gives weight only to measured neighbours, as in the original depth stamp. "
            "Path change compares those two conversions of the same prediction. None of these layers tests real anatomy.")
        keys[count] = Path(cache.blob(bank.encode(report), "json")).stem
    source, = sources
    menu = dict(schema=1, source=source, methods=list(keys.values()))
    return dict(schema=1, source=source, originalIndex=measured["index"], keys=keys, counts=counts,
                index=Path(cache.blob(bank.encode(menu), "json")).stem)


def link(record):
    from h3_publish import URL
    one, four = (record["keys"][s] for s in ("1", "4"))
    return URL + "&" + urlencode(dict(geometry=record["index"], a=one, b=four,
                                      region="Fit", l="matchedGap", r="matchedGap"))


def replay():
    import h3_drive_plan as d
    import h3_sample_review as review

    solver, _, _, token, plan = review.start("feather")
    original = review.read_front(solver.spec).view
    saved = d.read(d.h3.HERE / "studio-offsets.json")
    if saved["source"] != plan["image"] or saved["samples"] != token:
        raise ValueError("Restore the same archived photo and observations")
    cache = review.Cache(review.BANK, False)
    return publish(cache, saved["measurements"], solver.data, solver.standard, original)


if __name__ == "__main__":
    import argparse
    import h3_drive_plan as d

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the saved comparison, entirely offline")
    args = parser.parse_args()
    study = replay()
    if args.check:
        if study != d.read(d.h3.HERE / "studio-registration.json"):
            raise ValueError("Saved comparison or measurements changed")
        print(link(study))
    else:
        print(d.encode(study).decode())
