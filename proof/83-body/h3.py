"""Orla / H3 Image. Prepare private guides, or build and execute two graphs on the pod."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "h3-models.json").read_bytes())
DESIGN = "3c8622bf14b54809f9d9483509be5e12c8d2370d6d4f61f18c66c8ddb229d471"
PORTRAIT = "13d97a39f9ed338e49fe3ea8f555ba88ddda2f435ab9401d95debd2afd1317ce"
CROP = (0, 0, 765, 1312)
SIZE = (5632, 8448)
SEED = 12345
EDIT_SEED = 12346


def job_seed(spec):
    """Keep edits paired. An explicit control can break a seed shared with its input."""
    seed = (spec or {}).get("seed", SEED)
    if seed not in (SEED, EDIT_SEED):
        raise ValueError("Unregistered noise experiment")
    return seed


SERVER = "http://127.0.0.1:8188"
BASE = "The standing adult woman in <Picture 1> is <Subject 1>."
DONOR = "The facial identity of the adult woman in <Picture 2> is <Subject 2>."
TARGET = """The target image is a single photorealistic full-length front elevation of one fictional 26-year-old woman for a 3D modelling studio. <Subject 1> keeps her height, scale, forward orientation, full naturally projecting bust, broad rounded hips, substantial thighs and calves and bare feet. Give her a more athletic build with gentle definition in her shoulders and arms, a narrower waist and a softly toned abdomen. Change her face, hair, outfit, arm position and background."""
TRANSFER = """<Subject 2> supplies her exact facial proportions, features, complexion and expression, seen straight on with level eyes. Keep the hair, jewellery, head tilt, lighting and framing of the portrait out of the result."""
DETAIL = """Her face has softly rounded full cheeks, a soft chin, bright green eyes under strong dark arched brows, a straight nose and full lips with a distinct Cupid's bow and a faint closed smile. Fine irregular freckles cross the nose, cheeks and forehead on fair flushed skin. Her scalp is completely bald, smoothly rounded and naturally shaded with both ears visible. Her ears are bare. Replace the green tank and shorts with flat, fully opaque matte cobalt-blue scan panels. Two separate rounded panels fully cover the chest on each side. A wide tapered pelvic panel extends to full seat coverage with the outer hips clear. The blue changes only surface colour. Shading follows the same uninterrupted curves across its edges without straps, raised rims, stitching, wrinkles, lift or compression. Stand upright with weight balanced, feet parallel hip-width apart, arms held symmetrically out 22 degrees from vertical, open palms forward, relaxed straight fingers slightly separated and clear of the thighs. Use a level long-lens camera at mid-height, even diffuse daylight, a seamless white background, natural unretouched skin texture and crisp focus throughout. The figure fills 91 percent of the frame height with clear margins around her crown, fingers and soles. The photograph has no lettering."""


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prompt(variant):
    return " ".join([BASE, DONOR, TARGET, TRANSFER, DETAIL] if variant == "portrait"
                    else [BASE, TARGET, DETAIL])


def prepare(folder):
    from PIL import Image
    sys.path.insert(0, str(HERE.parent / "82-references"))
    import designs
    spec, raw = designs.approved("orla")
    if spec["sha256"] != DESIGN or digest(folder / "portrait.png") != PORTRAIT:
        raise ValueError("Restore the signed sheet and the supplied face guide")
    with Image.open(io.BytesIO(raw)) as im:
        im.crop(CROP).convert("RGB").save(folder / "body.png")
    print("Approved front", digest(folder / "body.png"))
    for v in ("description", "portrait"):
        print(v, prompt(v))


def graph(variant, nodes, spec=None):
    from comfy_script.runtime import Workflow
    files = {Path(p).parent.name: Path(p).name for p in LOCK["files"]}
    model = nodes["UNETLoader"](unet_name=files["diffusion_models"], weight_dtype="default")
    clip = nodes["CLIPLoader"](clip_name=files["text_encoders"], type="minimax", device="default")
    vae = nodes["VAELoader"](vae_name=files["vae"])
    if spec is None:
        spec = dict(guides=["body.png"] + (["portrait.png"] if variant == "portrait" else []),
                    prompt=prompt(variant), size=SIZE, sampler="lcm")
    if spec.get("lora"):
        raise ValueError("This capture uses the base checkpoint alone")
    inputs = {f"images.image_{i}": nodes["LoadImage"](image=name)[0]
              for i, name in enumerate(spec["guides"], 1)}
    cond, latent = nodes["MiniMaxH3ImageConditioning"](
        clip=clip, vae=vae, prompt=spec["prompt"], width=spec["size"][0], height=spec["size"][1], **inputs)
    if spec["sampler"] == "lcm":
        sampler = nodes["SamplerLCM"](s_noise=1.1, s_noise_end=0.9, noise_clip_std=0.0)
    elif spec["sampler"] == "euler":
        sampler = nodes["KSamplerSelect"](sampler_name="euler")
    else:
        mode = {"spectral": "spectral 6 (fast, highest likeness)",
                "texture": "spectral + texture 8 (richest detail)",
                "classic": "texture 8 (v1.1 classic)"}[spec["sampler"]]
        sampler = nodes["H3RealismSampler"](mode=mode, eta=.65 if spec["sampler"] == "classic" else .85,
                                            spectral_cutoff=.25, hf_scale=1., detail=.07, texture_from=.55)
    samples, _ = nodes["SamplerCustomAdvanced"](
        noise=nodes["RandomNoise"](noise_seed=job_seed(spec)),
        guider=nodes["BasicGuider"](model=model, conditioning=cond),
        sampler=sampler,
        sigmas=nodes["BasicScheduler"](model=model, scheduler="simple", steps=6, denoise=1.0),
        latent_image=latent)
    rgb = nodes["VAEDecode"](samples=samples, vae=vae)
    output = nodes["SaveImage"](images=rgb, filename_prefix=variant)
    wf = Workflow(queue=False, outputs=[output])
    data = json.loads(wf.api_format_json())
    for item in data.values():
        if item["class_type"] == "MiniMaxH3ImageConditioning":
            item["inputs"].pop("images", None)
            assert all(k in item["inputs"] for k in inputs)
    return data


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def render(variant, data, spec=None):
    import requests
    from PIL import Image
    dest = HERE / variant
    dest.mkdir(exist_ok=True)
    write(dest / "graph.json", data)
    start = time.monotonic()
    with (dest / "submitted").open("x") as f:
        f.write(str(time.time()))
    response = requests.post(SERVER + "/prompt", json={"prompt": data}, timeout=60)
    if response.status_code == 400:
        write(dest / "validation.json", response.json())
        raise RuntimeError("Graph rejected. Inspect validation.json before any submission.")
    response.raise_for_status()
    pid = response.json()["prompt_id"]
    print(variant, pid, flush=True)
    (dest / "prompt_id").write_text(pid)
    while True:
        view = requests.get(SERVER + "/history/" + pid, timeout=30)
        view.raise_for_status()
        history = view.json().get(pid)
        if history:
            break
        time.sleep(3)
    write(dest / "history.json", history)
    if history["status"]["status_str"] != "success":
        raise RuntimeError(f"{variant} failed, see private history")
    image, = [im for v in history["outputs"].values() for im in v.get("images", [])]
    path = HERE / "ComfyUI/output" / image["subfolder"] / image["filename"]
    with Image.open(path) as im:
        size = tuple(spec["size"]) if spec else SIZE
        if im.size != size or im.format != "PNG":
            raise ValueError("Unexpected output dimensions or encoding")
        im.verify()
    path.rename(dest / "image.png")
    files = spec["guides"] if spec else ["body.png"] + (["portrait.png"] if variant == "portrait" else [])
    meta = dict(variant=variant, seconds=round(time.monotonic()-start, 3), design=DESIGN,
                seed=job_seed(spec), size=size, crop=CROP, modelLock=digest(HERE / "h3-models.json"),
                inputs={p: digest(HERE / "ComfyUI/input" / p) for p in files},
                graph=digest(dest / "graph.json"), sha256=digest(dest / "image.png"))
    if spec:
        meta["study"] = spec
        meta["extensions"] = digest(HERE / "h3-turn-models.json")
    write(dest / "receipt.json", meta)
    print(variant, meta, flush=True)


def worker():
    from comfy_script import runtime
    runtime.load(SERVER, watch=False, save_script_source=False)
    from comfy_script.runtime.node import nodes
    variants = ("description", "portrait")
    graphs = {v: graph(v, nodes) for v in variants}
    for v in variants:
        if (HERE / v / "receipt.json").exists():
            continue
        render(v, graphs[v])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["prepare", "worker"])
    args = cli.parse_args()
    if args.mode == "prepare":
        prepare(HERE.parents[1] / ".cache/body83/h3")
    else:
        worker()
