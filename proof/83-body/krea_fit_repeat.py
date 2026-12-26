"""Audit fresh attempts at one prompt and check the four-view layout across designs."""

from krea_fit import ROOT, planned
from krea_fit_review import archive, record
from krea_fit_sheet import check
from krea_seed_export import difference
from krea_tint import read, encode

OUTPUT = ROOT.parent / "Orla-four-view-check.zip"


def matched(g0, g1, *, seed_change=False):
    """Compare every field except output filenames and the declared seed change."""

    def normalize(g, expected):
        save = g["save"]
        s = g["sampler"]
        inputs = s["inputs"]
        if inputs["seed"] != expected or save["class_type"] != "SaveImage":
            raise ValueError("Check seed or output")
        return {
            **g,
            "save": dict(save, inputs=dict(save["inputs"], filename_prefix="audit")),
            "sampler": dict(s, inputs=dict(inputs, seed=707)),
        }

    if normalize(g0, 707) != normalize(g1, 708 if seed_change else 707):
        raise ValueError("Graphs differ")


def run():
    data = planned()
    names = ["y3", "u1", "u2", "u3", "u4", "i1", "i2", "i3", "i4"]
    names.extend(n for n, item in data.items() if item["group"] == "crosscheck")
    rows = {n: record(n, data[n]) for n in names}
    if len(rows) != 15 or len({v["request"] for v in rows.values()}) != len(rows):
        raise ValueError("Check distinct requests")
    screens = {n: check(n, teal=True) for n in rows}
    pairs = {}
    for orig, again, other in [
        ("u3", "u3repeat", "u3708"),
        ("z707", "zrepeat", "z708"),
    ]:
        original = read(ROOT / (orig + ".json"))
        for n in (again, other):
            matched(original, read(ROOT / (n + ".json")), seed_change=n == other)
            pairs[n] = dict(
                comparedWith=orig,
                changedSeed=n == other,
                **difference(ROOT / (orig + ".png"), ROOT / (n + ".png")),
            )
    extra = {
        "Repeat.json": encode(pairs),
        "Counts.json": encode(screens),
        "Readme.txt": (
            "Four-view design test on one warm A40. Vanilla Krea 2 Turbo FP8 scaled. "
            "Each PNG is a single sample from noise. No reference photo or LoRA enters these graphs.\n\n"
            "Start with U3. Y3 is the baseline. U1 to U3 add a second description over the seat, bust or both. "
            "U4 uses stronger words. I1 and I2 narrow the areas. I3 starts the second description at step two. "
            "I4 uses explicit phrasing for both features. Zbase and Z707 apply the control and the U3 method to a different adult.\n\n"
            "U3repeat and Zrepeat only change the output filename. The sampler ran again. U3708 and Z708 also change the seed by one. "
            "Repeat.json contains mean absolute channel error, maximum channel error, pixels with over eight levels of difference in any channel "
            "and file equality. Counts.json uses three thresholds to identify separate teal outfits. "
            "Check the actual images for orientation, clipping, likeness and shadows. Counting outfits cannot validate those properties. "
            "This test covers four views in one image. It cannot certify independent cameras or sculpting data.\n"
        ).encode(),
    }
    archive(OUTPUT, names, rows, True, extra)
    print(encode(pairs).decode())
    print({k: v["counts"] for k, v in screens.items()})


if __name__ == "__main__":
    run()
