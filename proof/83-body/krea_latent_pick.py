"""Export just the single, text-only 707 likeness and chronological recipe."""

from zipfile import ZipFile, ZipInfo

from krea_ciara import a8_text
from krea_flash_plan import COPPER
from krea_latent_detail import archive_wording
from krea_latent_review import path
from krea_latent_run import ROOT, inputs
from krea_review import digest, bank
from krea_switch import FIRST


def recipe(g):
    if inputs(g, "wording") or g["positive"]["inputs"]["text"] != a8_text():
        raise ValueError("Check Ciara text")
    return f"""Orla  |  Ciara likeness study  |  707
Krea 2 Turbo, scaled FP8. No reference, pose control or LoRA.
This is the casting portrait. It has hair, a smile and directional light.

Use the included ComfyUI API graph as saved. For manual entry, both
KSamplerAdvanced nodes share one 8-step Euler / simple schedule at CFG 1.
The seed is 707. The empty latent is 768 by 960, batch size 1.
The negative conditioning at each step is its own positive zeroed out.

{g["base"]["inputs"]["unet_name"]}
{g["clip"]["inputs"]["clip_name"]}  (type krea2)
{g["vae"]["inputs"]["vae_name"]}

1  |  Step 1, new description
Start 0, end 1. Add noise, keep leftover noise.

{g["initial"]["inputs"]["text"]}

2  |  Steps 2 to 8, Media Lab Ciara v6 A8
Continue the first latent. Start 1, end 8. Disable added noise,
finish denoising and decode once.

{g["positive"]["inputs"]["text"]}

The A8 prompt and seed come from the historical recipe. The opening
prompt, switch, resolution, schedule and stock model are this experiment.
Changing resolution alters the noise field and may change the face.
Prompt provenance
https://github.com/ryannel/media-lab/blob/d82a5db825b8a37c7b0fec1d92a510b990502dbb/characters/ciara/dataset/v6/manifest.json
"""


def export():
    r = bank.read(ROOT / "raw.json")["records"][COPPER]
    files = {}
    for ext, field in (("png", "photo"), ("json", "graph")):
        p = path(COPPER).with_suffix("." + ext)
        if digest(p) != r[field]:
            raise ValueError(p)
        files[p.name] = p.read_bytes()
    g = bank.read(path(COPPER).with_suffix(".json"))
    expect = archive_wording(a8_text())["archive"][COPPER]
    expect["save"]["inputs"]["filename_prefix"] = COPPER
    if g != expect or r["inputs"] or r["samplerCached"]:
        raise ValueError("Unexpected capture")
    files["prompt.txt"] = recipe(g).encode()
    (ROOT / "prompt.txt").write_bytes(files["prompt.txt"])
    dest = FIRST / "Ciara-707-Orla.zip"
    with ZipFile(dest, "w") as z:
        for n, b in files.items():
            z.writestr(ZipInfo(n), b)
    with ZipFile(dest) as z:
        if {n: z.read(n) for n in z.namelist()} != files:
            raise ValueError("Incomplete portrait export")
    print(dest.name, digest(dest))


if __name__ == "__main__":
    export()
