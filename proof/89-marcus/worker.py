"""Private headless MARCUS comparison. Run in an isolated ephemeral GPU workspace."""

from pathlib import Path
import sys, time, json, hashlib, subprocess, os
from concurrent.futures import ThreadPoolExecutor

BASE = "meituan-longcat/LongCat-Image-Edit"
PINS = {
    BASE: "7b54ef423aa7854be7861600024be5c56ab7875a",
    "luh0502/MARCUS-Avatar": "1f16073d32a221b81146d8e8190b2a5d1b7f933f",
}
ADAPTER = "ckpts/lora_inpainting/transformer_caption"
ALIGN = "ckpts/lora_dalign/33000.safetensors"
STEPS = (31, 40)
SEED = 842
NEGATIVE = "blocked pores, directional shadows, studio light, blurring, UV seams, clipping, cartoon"
PROMPTS = {
    "texture": "Complete the missing parts of this unwrapped UV texture of a human face. Preserve this identity, age, asymmetries, pigments and marks. Match natural detail all the way to the edges of the chart.",
    "albedo": "A flat, unlit diffuse albedo UV map of this human face, with natural variation in skin pigment, original fine marks and capillaries. Remove directional shadows, highlights and ambient occlusion.",
    "normal": "A detailed tangent space normal map for this human face UV chart. Preserve pores, shallow folds and creases. Show surface orientation only, free of pigmentation and illumination.",
    "rsd": "A technical packed material texture for this UV face. Red channel for local roughness, green for specular reflectivity, blue for fine displacement, including pores and fine lines.",
}


def sha(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        while data := f.read(4 << 20):
            h.update(data)
        return h.hexdigest()


def fetch(row):
    repo, f = row
    k = f["rfilename"]
    if ".." in k or not k[0].isalpha():
        raise ValueError(k)
    output = Path("base" if repo == BASE else "adapters") / k
    output.parent.mkdir(exist_ok=True, parents=True)
    part = output.with_suffix(output.suffix + ".tmp")
    if not output.is_file() and (not part.exists() or part.stat().st_size != f["size"]):
        url = f"https://huggingface.co/{repo}/resolve/{PINS[repo]}/{k}"
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--max-time",
                "5400",
                url,
                "-o",
                str(part),
            ],
            check=True,
        )
    source = output if output.exists() else part
    if source.stat().st_size != f["size"]:
        raise RuntimeError("Size " + k)
    digest = sha(source)
    if "lfs" in f:
        if digest != f["lfs"]["sha256"]:
            raise RuntimeError("Digest " + k)
    else:
        blob = b"blob " + str(f["size"]).encode() + b"\0" + source.read_bytes()
        if hashlib.sha1(blob).hexdigest() != f["blobId"]:
            raise RuntimeError("Blob " + k)
    if source == part:
        part.replace(output)
    print("verified", k, flush=True)
    return str(output), digest


def provision():
    from urllib.request import urlopen

    if os.getenv("THRUM_OFFLINE") == "1":
        raise RuntimeError("Provisioning requires network access")

    rows = []
    for repo, pin in PINS.items():
        with urlopen(
            f"https://huggingface.co/api/models/{repo}/revision/{pin}?blobs=true",
            timeout=40,
        ) as data:
            info = json.load(data)
        if info["sha"] != pin:
            raise ValueError(repo)
        for f in info["siblings"]:
            k = f["rfilename"]
            if (
                repo == BASE and k.endswith((".safetensors", ".json", ".txt"))
            ) or k in (
                ADAPTER + "/adapter_model.safetensors",
                ADAPTER + "/adapter_config.json",
                ALIGN,
            ):
                rows.append((repo, f))
    with ThreadPoolExecutor(max_workers=6) as pool:
        report = dict(pool.map(fetch, sorted(rows, key=lambda a: -a[1]["size"])))
    Path("hashes.json").write_text(json.dumps(report, indent=2))


def init():
    import torch, diffusers
    from longcat_image.models import LongCatImageTransformer2DModel as Transformer
    from longcat_image.models.pipeline_longcat_inpainting import (
        LongCatImageInpaintingPipeline as Fill,
    )
    from longcat_image.models.pipeline_intrinsix_image_edit import (
        IntrinsiXEditPipeline as Maps,
    )
    from longcat_image.models.batch_lora import inject_trainable_batched_lora
    from longcat_image.models.cross_intrinsic_attention import (
        CrossIntrinsicAttnProcessor2_0,
    )
    from safetensors.torch import load_file
    from peft import PeftModel

    diffusers.LongCatImageTransformer2DModel = Transformer

    def make():
        return Transformer.from_pretrained(
            "base",
            subfolder="transformer",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )

    pipe = Fill.from_pretrained(
        "base", transformer=make(), torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.transformer = PeftModel.from_pretrained(
        pipe.transformer,
        str(Path("adapters") / ADAPTER),
        adapter_name="inpainting",
        local_files_only=True,
    )
    pipe.transformer.set_adapter("inpainting")
    pipe.to("cuda:0")
    t = make()
    inject_trainable_batched_lora(
        model=t,
        target_modules={
            "to_k",
            "to_q",
            "to_v",
            "to_out.0",
            "add_k_proj",
            "add_q_proj",
            "add_v_proj",
            "to_add_out",
            "ff.net.0.proj",
            "ff.net.2",
            "ff_context.net.0.proj",
            "ff_context.net.2",
        },
        lora_configs=[{"r": 32, "dropout_p": 0.0, "scale": 1.0} for _ in range(3)],
        verbose=False,
    )
    state = load_file(str(Path("adapters") / ALIGN))
    report = t.load_state_dict(state, strict=False)
    print(
        "Cross-channel adapter",
        len(state),
        "keys,",
        len(report.unexpected_keys),
        "unexpected",
        flush=True,
    )
    if len(report.unexpected_keys) > 0.01 * len(state):
        raise ValueError("Adapter mismatch")
    maps = Maps(
        scheduler=pipe.scheduler,
        vae=pipe.vae,
        text_encoder=pipe.text_encoder,
        tokenizer=pipe.tokenizer,
        text_processor=pipe.text_processor,
        transformer=t.to("cuda:0"),
    )
    maps.set_attn_processor(CrossIntrinsicAttnProcessor2_0())
    maps.to("cuda:0")
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    for model in (pipe, maps):
        model.set_progress_bar_config(disable=True)
    return pipe, maps


def write_image(img, path):
    tmp = path.with_suffix(".tmp")
    img.save(tmp, format="PNG")
    tmp.replace(path)


def run():
    from PIL import Image
    import torch

    pipe, maps = init()
    device = "cuda:0"
    generator = lambda: torch.Generator(device).manual_seed(SEED)
    for name in sys.argv[2:]:
        assert name.isdigit()
        path = Path(name)
        source = path / "masked.png"
        photo = Image.open(source).convert("RGB")
        assert photo.size == (1024, 1024)
        start = time.monotonic()
        print("Start", name, flush=True)
        fill = path / "filled.png"
        if fill.exists():
            image = Image.open(fill).convert("RGB")
        else:
            image = pipe(
                image=photo,
                ref_image=None,
                prompt=PROMPTS["texture"],
                negative_prompt=NEGATIVE,
                num_inference_steps=STEPS[0],
                generator=generator(),
                guidance_scale=1.0,
            ).images[0]
            write_image(image, fill)
        seconds = time.monotonic() - start
        print("Filled", name, round(seconds, 2), flush=True)
        imgs = maps(
            image,
            prompt_albedo=PROMPTS["albedo"],
            prompt_normal=PROMPTS["normal"],
            prompt_rsd=PROMPTS["rsd"],
            negative_prompt_albedo=NEGATIVE,
            negative_prompt_normal=NEGATIVE,
            negative_prompt_rsd=NEGATIVE,
            guidance_scale=2.0,
            num_inference_steps=STEPS[1],
            generator=generator(),
        ).images
        if len(imgs) != 3:
            raise ValueError("Missing output")
        for k, img in zip(("albedo", "normal", "rsd"), imgs):
            write_image(img, path / (k + ".png"))
        meta = dict(
            seed=SEED,
            steps=STEPS,
            pins=PINS,
            source=sha(source),
            worker=sha(__file__),
            seconds=round(time.monotonic() - start, 3),
            fill=round(seconds, 3),
            peak=round(torch.cuda.max_memory_allocated() / 1e9, 3),
            hashes={f.name: sha(f) for f in path.glob("*.png")},
        )
        tmp = path / "ready.tmp"
        tmp.write_text(json.dumps(meta, indent=2))
        tmp.replace(path / "ready.json")
        print("Completed", name, meta["seconds"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "provision":
        provision()
    elif sys.argv[1] == "run":
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        run()
