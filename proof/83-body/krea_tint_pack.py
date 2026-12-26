"""Store the original 707 samples and human-readable text. No worker required."""

import csv
from io import StringIO
from hashlib import sha256
from zipfile import ZipFile, ZipInfo
from urllib.parse import urlencode

from krea_tint import ROOT, BASE, OLD, read, encode, exact, planned, digest
from krea_tint_review import records
from krea_review import URL, publish
from krea_seed_export import verify_archive, difference

ARCHIVE = BASE / "Orla-707-colour-tests.zip"
PICKS = BASE / "Orla-707-colour.zip"


def prompt(g):
    text = [
        "Vanilla Krea 2 Turbo, scaled FP8, seed 707, 768 x 960, 8 Euler steps, simple",
        "Qwen3-VL 4B BF16 text encoder, Wan 2.1 decoder. Start from noise. Decode once.",
    ]
    samplers = [
        (n, v["inputs"]) for n, v in g.items() if v["class_type"] == "KSamplerAdvanced"
    ]
    # Keep a complete record of any regional sampling used by earlier trials.
    if "mouth" in g:
        step = g["face"]["inputs"]["end_at_step"]
        weight = g["mouthmask"]["inputs"]["value"]
        text.append(
            f"After step 3, continue the same noisy sample with two different text schedules. "
            f"After step {step}, take a 216 x 144 region from the mouth branch (bow) at (272, 464) "
            f"and join it to the face branch at (272, 456) with strength {weight} and a 38 px feather. "
            "Positions use image coordinates. Both branches use the same noise. "
            "Resume one sampler and decode once. Use the adjacent API graph for the exact routing."
        )
    if "lips" in g:
        step = g["sampler"]["inputs"]["start_at_step"]
        width, height = (g["form"]["inputs"][k] for k in ("width", "height"))
        y = g["field"]["inputs"]["index"] * 8
        x1, y1 = (g["lips"]["inputs"][k] for k in ("x", "y"))
        text.append(
            f"After step {step}, increase lip fullness within the noisy latent. "
            f"Take a 224 x 128 field at (264, {y}), resample to {width} x {height} "
            f"using bicubic interpolation, and return it at ({x1}, {y1}) with a 48 px feather. "
            "Positions use image coordinates. Finish denoising with the same prompt. "
            "The original frame size stays fixed. See the adjacent API graph."
        )
    if "finish" in g or "shape" in g:
        key = "finish" if "finish" in g else "shape"
        stage = (
            "After the last sampling step, before decode"
            if key == "finish"
            else "Before the last sampling step"
        )
        field_y = g["field"]["inputs"]["index"] * 8
        x = g[key + "columns"]["inputs"]["index"] * 8
        y = g[key + "crop"]["inputs"]["index"] * 8
        size = g["form"]["inputs"]
        weight = g[key + "mask"]["inputs"]["value"]
        text.append(
            f"{stage}, reshape the mouth in the latent. Extract a 224 x 128 field at "
            f"(264, {field_y}), resample to {size['width']} x {size['height']} by bicubic "
            f"interpolation, then take 192 x 96 at ({x}, {y}). Return this to (280, 480) "
            f"with a 24 px feather and strength {weight}. Positions use image coordinates. "
            "This is a geometric control beyond the prompt. No image is loaded."
        )
    for name, s in sorted(samplers, key=lambda p: (p[1]["start_at_step"], p[0])):
        a, b = s["start_at_step"] + 1, s["end_at_step"]
        span = f"Step {a}" if a == b else f"Steps {a} to {b}"
        pos = g[s["positive"][0]]["inputs"]["text"]
        neg = g[s["negative"][0]]["inputs"].get("text")
        text.extend(
            [f"{span}, guidance {s['cfg']}, {name} from {s['latent_image'][0]}", pos]
        )
        if neg:
            text.extend(["Negative prompt", neg])
    return ("\n\n".join(text) + "\n").encode()


def save(z, k, r, label, *, root=ROOT):
    p = root / (k + ".png")
    g = p.with_suffix(".json")
    if digest(p) != r["photo"] or digest(g) != r["graph"]:
        raise ValueError(k)
    txt = prompt(read(g))
    exact(p.with_suffix(".txt"), txt, True)
    for ext, token in (
        (".txt", txt),
        (".json", g.read_bytes()),
        (".png", p.read_bytes()),
    ):
        z.writestr(ZipInfo(label + ext), token)


def audit(*, root=ROOT, graphs=None):
    names = planned() if graphs is None else graphs
    if any(
        {p.stem for p in root.glob("*." + ext)} != names.keys()
        for ext in ("sent", "history", "sha")
    ):
        raise ValueError("Check capture list")
    return records(list(names), False, root=root, graphs=names)


def backup(*, root=ROOT, archive=ARCHIVE, graphs=None):
    data = audit(root=root, graphs=graphs)
    token = encode(data)
    exact(root / "receipts.json", token, True)
    with ZipFile(archive, "w") as z:
        z.writestr(ZipInfo("receipts.json"), token)
        for k, r in data.items():
            save(z, k, r, r["group"] + "/" + k, root=root)
    verify_archive(archive)
    with ZipFile(archive) as z:
        for k, r in data.items():
            for ext, key in ((".png", "photo"), (".json", "graph")):
                if sha256(z.read(r["group"] + "/" + k + ext)).hexdigest() != r[key]:
                    raise ValueError(k)
    print(
        len(data), "verified unique requests, unedited decodable PNGs and graph backups"
    )


def view(data, names, *, root=ROOT, label="707 colour tests"):
    paths = {k: root.name + "/" + k for k in names}
    title = publish(label, paths, {v: data[k] for k, v in paths.items()})
    start = read(OLD / "portraits.json")["key"]
    return {
        k: URL
        + start
        + "&"
        + urlencode(dict(b=title, u="direct5b", v=k, region="Face", free=1))
        for k in names
    }


def export(
    names,
    *,
    root=ROOT,
    graphs=None,
    picks=PICKS,
    label="707 colour tests",
    control=OLD / "direct5b.png",
    note=None,
):
    data = audit(root=root, graphs=graphs)
    if not names or len(set(names)) != len(names) or not set(names) <= data.keys():
        raise ValueError("Check shortlist")
    exact(root / "receipts.json", encode(data), False)
    for k, r in data.items():
        stats = read(root / (k + ".metrics"))
        if any(stats[a] != v for a, v in r.items()):
            raise ValueError(k)
        data[k] = stats
    urls = view(data, names, root=root, label=label)
    doc = dict(
        records=data,
        urls=urls,
        choice=names[0],
        shortlist=names,
        control=difference(control, root / "control.png"),
    )
    exact(root / "report.json", encode(doc), True)
    buf = StringIO()
    table = csv.writer(buf, lineterminator="\n")
    table.writerow(
        "name,5B distance,Ciara distance,hair red,skin red,eye green minus red,eye green minus blue,lip height,lip width,roll,small dark marks".split(
            ","
        )
    )
    for n, r in data.items():
        table.writerow(
            [
                n,
                r["change"],
                r["ciara"],
                r["hair"]["red"],
                r["hair"]["skin"]["lab"][1],
                r["iris"]["primary_g_minus_r"],
                r["iris"]["primary_g_minus_b"],
                r["lips"]["height"],
                r["lips"]["width"],
                r["roll"],
                r["peaks"]["5"],
            ]
        )
    with ZipFile(picks, "w") as z:
        for i, k in enumerate(names, 1):
            save(z, k, data[k], f"{i:02}-{k}", root=root)
        for ext in (".png", ".json", ".txt"):
            z.writestr(
                ZipInfo("00-original-5B" + ext), (OLD / ("direct5b" + ext)).read_bytes()
            )
        z.writestr(ZipInfo("measurements.csv"), buf.getvalue().encode())
        z.writestr(ZipInfo("README.txt"), (note or NOTE).encode())
    verify_archive(picks)
    return urls


NOTE = """Orla | text-only revisions of 5B 707

00 is the original 5B, 01 the recommended candidate. All numbered PNGs are
unaltered 768 x 960 samples. Each has a plain text record and an exact
ComfyUI API graph. No input photo, edit encoder or LoRA enters these graphs.
No decoded image was resized or retouched. Use the complete graph to keep
the timing. The regional tests use a second description or resample a local
area around the mouth during sampling or just before the decoder.
The TXT files specify which method,
when and where. All other tests use only a sequence of text prompts.

The CSV includes all trials. Distances are 25-point means at common pupil
spacing, expressed in units of that spacing. Roll is in degrees. Hair is the
mean of the median CIELAB a* in three fixed patches. Skin uses a forehead
patch. Eye values are median code differences around the two pupils. Lip
height excludes the opening and averages three central readings. Width and
height use 144 pixels between pupils. Marks count small dark peaks including
grain over three skin areas. Light, alignment and expression affect these
measurements. Treat this as a casting study only.
"""
