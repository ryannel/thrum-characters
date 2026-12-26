"""Native photographic tests. Distinguish added texture from supported detail."""

from argparse import ArgumentParser
from zipfile import ZipFile, ZipInfo
import cv2
import numpy as np
from PIL import Image
from krea_a8 import HOME, TARGET, PORTRAIT, a8_text, read, measure, bank, URL, digest
from krea_portrait import write
from krea_validation import PHOTO, OUT

PATCHES = {
    "forehead": (421, 333, 563, 398),
    "cheek": (332, 586, 420, 689),
    "cheekFar": (591, 622, 658, 692),
    "eye": (352, 471, 486, 554),
    "wall": (851, 53, 985, 155),
}
EXTRA = ("stocklarge", "freshother", "stocklimit", "freshlimit")


def extras():
    """Compare at the same 5.2 MP grid. Alter one seed to test new texture."""
    g = read("labsoft")
    if g["positive"]["inputs"]["text"] != a8_text() or "init" in g:
        raise ValueError("Check original graph")
    g["latent"]["inputs"].update(width=2048, height=2560)
    write(EXTRA[0], g)
    g = read("freshphoto")
    g["sampler"]["inputs"]["seed"] = 708
    write(EXTRA[1], g)
    for key, source, node in (
        ("stocklimit", "labsoft", "latent"),
        ("freshlimit", "freshphoto", "scaled"),
    ):
        g = read(source)
        g[node]["inputs"].update(width=1600, height=2000)
        write(key, g)
    print(" ".join(EXTRA))


def gray(pic):
    return cv2.cvtColor(np.array(pic.convert("RGB")), cv2.COLOR_RGB2GRAY).astype("f")


def frequency(pic, base, size=1024):
    """Compare fine contrast at common pitch with a fixed unwarped reference."""
    if pic.width * 5 != pic.height * 4 or pic.width < size:
        raise ValueError("Not a 4:5 portrait")
    w, h = pic.size
    target = (size, 5 * size // 4)

    def bands(src):
        common = src.resize(target, Image.Resampling.LANCZOS)
        a = gray(common)
        return a - cv2.GaussianBlur(a, (0, 0), 2.7), gray(src) - gray(
            common.resize(src.size, Image.Resampling.LANCZOS)
        )

    band, fine = bands(pic)
    ref, _ = bands(base)
    out = {}
    for name, (x, y, a, b) in PATCHES.items():
        relative = np.s_[y:b, x:a]
        scale = w / size
        native = np.s_[
            round(y * scale) : round(b * scale), round(x * scale) : round(a * scale)
        ]
        lhs, rhs = band[relative], ref[relative]
        # Fixed comparison and best translation within four pixels. No rotation,
        # expression fitting or re-sampling individual features.
        scores = cv2.matchTemplate(
            band[y - 4 : b + 4, x - 4 : a + 4], rhs, cv2.TM_CCOEFF_NORMED
        )
        _, score, _, shift = cv2.minMaxLoc(scores)
        out[name] = dict(
            contrast=round(float(lhs.std()), 3),
            extraRMS=round(float(np.sqrt(np.mean(fine[native] ** 2))), 3),
            correlation=round(float(scores[4, 4]), 4),
            best=round(score, 4),
            shift=[int(v) - 4 for v in shift],
        )
    return out


def alternative(first, second):
    with (
        Image.open(HOME / (first + ".png")) as a,
        Image.open(HOME / (second + ".png")) as b,
    ):
        if a.size != b.size:
            raise ValueError("Check pair")

        def residual(src):
            q = src.resize((1024, 1280), Image.Resampling.LANCZOS)
            return gray(src) - gray(q.resize(src.size, Image.Resampling.LANCZOS))

        p, q = residual(a), residual(b)
    scores = {}
    for name, (x, y, a, b) in PATCHES.items():
        region = np.s_[2 * y : 2 * b, 2 * x : 2 * a]
        scores[name] = dict(
            correlation=round(
                float(np.corrcoef(p[region].ravel(), q[region].ravel())[0, 1]), 4
            ),
            differenceRMS=round(
                float(np.sqrt(np.mean((p[region] - q[region]) ** 2))), 3
            ),
        )
    return scores


NOTES = """Ciara · Krea 2 Turbo · individual native portraits

The supplied PNG is the likeness reference. All frames have seed 707 except
freshother (708). stocklarge, stocklimit, labsoft and a8text are independent generations
from the historical A8 prompt on vanilla Turbo, without image conditioning.
a8gentle and fresh* use the supplied portrait, a shorter prompt and low
denoise. No pose or identity adapters were used for this test.

Use the stock series to judge generation from text. Use the other images to
judge likeness with the supplied reference. Newly generated small-scale
texture is not measured skin detail. The evidence reports the change in
fine structure after resizing back to the original dimensions, and the
effect of a different sampling seed at the same input. A correlation near
one is evidence of agreement within the tested crop. It does not certify
that invented freckles or pores are present on a real subject.

These are unmodified Krea PNGs. They contain hair, earrings, directional
light and other features of the original look development. They are separate
from the technical plates for sculpting.
"""


def review():
    if digest(TARGET) != PORTRAIT:
        raise ValueError("Wrong concept image")
    names = ("labsoft", "a8text", "a8gentle", *PHOTO, *EXTRA)
    data = measure(names)
    source = Image.open(TARGET)
    rows = {"target": frequency(source, source)}
    keys = bank.read(HOME / "results.json")["keys"]
    links = {}
    for name, row in data.items():
        g = read(name)
        params = g["sampler"]["inputs"]
        if (
            row["samplerCached"]
            or any("lora" in p["class_type"].lower() for p in g.values())
            or g["base"]["inputs"]["unet_name"] != "krea2_turbo_fp8_scaled.safetensors"
            or params["seed"] != (708 if name == "freshother" else 707)
        ):
            raise ValueError("Different model, cached or unexpected seed")
        if "init" in g or "initial" in g:
            if row["inputs"] != {"target.png": PORTRAIT}:
                raise ValueError("Wrong conditioning")
            with Image.open(HOME / (name + ".png")) as output:
                rows[name] = frequency(output, source)
        elif (
            row["inputs"]
            or g["positive"]["inputs"]["text"] != a8_text()
            or params["steps"] != 12
        ):
            raise ValueError("Wrong independent prompt")
        links[name] = URL + keys["target"] + "&b=" + row["key"] + "&region=Face"
    a, b = read("freshphoto"), read("freshother")
    a.pop("save")
    b.pop("save")
    b["sampler"]["inputs"]["seed"] = 707
    if a != b:
        raise ValueError("Only change the seed")
    result = dict(
        target=PORTRAIT,
        images=data,
        texture=rows,
        seedChange=alternative("freshphoto", "freshother"),
        urls=links,
    )
    content = bank.encode(result)
    (OUT / "optics.json").write_bytes(content)
    path = HOME / "Ciara-Krea-native.zip"
    with ZipFile(path, "w") as archive:

        def add(key, payload):
            archive.writestr(ZipInfo(key), payload)

        add("README.txt", NOTES.encode())
        add("measurements.json", content)
        add("A8.txt", (a8_text() + "\n").encode())
        add("inputs/target.png", TARGET.read_bytes())
        for n in names:
            folder = "with-portrait" if data[n]["inputs"] else "from-text"
            add(folder + "/" + n + ".png", (HOME / (n + ".png")).read_bytes())
            add("graphs/" + n + ".json", (HOME / (n + ".json")).read_bytes())
    with ZipFile(path) as archive:
        if (
            len(set(archive.namelist())) != len(archive.namelist())
            or archive.testzip() is not None
        ):
            raise ValueError("Corrupt export")
    print(path, digest(path), flush=True)
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", action="store_true")
    args = cli.parse_args()
    extras() if args.plan else review()
