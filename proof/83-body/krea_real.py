"""Prepare immutable private Krea and MiniMax proposals. This module has no submit action."""

from copy import deepcopy
from hashlib import sha256
import re
import sys
from krea_fit import a1, node
from krea_real_pod import BF, ROOT, INPUT
from krea_tint import encode, exact, digest

FACE_DETAIL = (
    "Unretouched close-up photograph of a beautiful twenty-two year old Northern Irish woman with a soft round face, "
    "full cheeks and a gentle closed lip smile. Bright emerald-green irises, softly arched dark brows, "
    "a straight little nose, very full rose pink lips with a soft Cupid's bow. "
    "Faint cinnamon freckles of many sizes scattered across her fair forehead, nose and cheeks. "
    "Long tousled copper-red hair, a pearl stud. Soft light from a window to the right, plain warm off-white wall. "
    "Sharp focus on the eyes. Bare skin, the fine texture of her cheeks is visible, tiny individual lashes, "
    "the soft down on her cheek catching the light. A natural RAW photograph on a full frame camera with an 85mm lens."
)


def portrait(bf=False, width=768):
    g = a1()
    if bf:
        g["base"]["inputs"]["unet_name"] = BF
    g["latent"]["inputs"].update(width=width, height=width * 5 // 4)
    return g


def lift(
    src,
    w,
    h,
    method="lanczos",
    denoise=0.28,
    text=FACE_DETAIL,
    steps=4,
    seed=707,
    prefix="",
    cfg=1.0,
    model="base",
):
    """Run a new sampling pass on the same latent or a VAE round trip."""
    g = deepcopy(src)
    if not (0 < denoise <= 1 and w % 16 == h % 16 == 0):
        raise ValueError("Check latent dimensions and noise")
    last = prefix + "draft"
    if last in g:
        raise ValueError("Duplicate pass")
    g[last] = g.pop("sampler")
    guide, up = prefix + "detail", prefix + "lift"
    size = dict(width=w, height=h, crop="disabled")
    if method in ("lanczos", "area"):
        g[prefix + "preview"] = node("VAEDecode", samples=[last, 0], vae=["vae", 0])
        g[prefix + "scale"] = node(
            "ImageScale", image=[prefix + "preview", 0], upscale_method=method, **size
        )
        g[up] = node("VAEEncode", pixels=[prefix + "scale", 0], vae=["vae", 0])
    elif method in ("bislerp", "bicubic", "bilinear"):
        g[up] = node("LatentUpscale", samples=[last, 0], upscale_method=method, **size)
    else:
        raise ValueError(method)
    g[guide] = node("CLIPTextEncode", clip=["clip", 0], text=text)
    g["sampler"] = node(
        "KSampler",
        model=[model, 0],
        latent_image=[up, 0],
        seed=seed,
        steps=steps,
        cfg=cfg,
        sampler_name="euler",
        scheduler="simple",
        denoise=denoise,
        positive=[guide, 0],
        negative=["negative", 0],
    )
    return g


def variant(sampler, scheduler, steps, width=768, staged=True):
    g = portrait(width=width)
    for k, i, j in [
        ("early", 0, 1),
        ("continued", 1, round(steps * 5 / 8)),
        ("sampler", round(steps * 5 / 8), steps),
    ]:
        g[k]["inputs"].update(
            sampler_name=sampler,
            scheduler=scheduler,
            steps=steps,
            start_at_step=i,
            end_at_step=j,
        )
    if not staged:
        g["sampler"] = node(
            "KSampler",
            model=["base", 0],
            positive=["change", 0],
            negative=["changezero", 0],
            latent_image=["latent", 0],
            seed=707,
            steps=steps,
            denoise=1.0,
            cfg=1.0,
            sampler_name=sampler,
            scheduler=scheduler,
        )
        for key in ("early", "continued"):
            del g[key]
    return g


def finish(g, w, h, method="lanczos", denoise=0.13, steps=5, text=None, prefix=""):
    # The Media Lab setup guide keeps the Qwen VAE for encode and Wan for the final decode.
    detail = text or (
        "A candid, unretouched portrait of a 22-year-old freckled Irish woman, bright green eyes and copper hair. "
        "Long wavy hair, tiny light brown freckles softly blended into the skin, soft closed lips with a hint of a smile, "
        "natural afternoon light, a small pearl stud. Fine natural skin and hair texture, the eyes in sharp focus. Shot on an 85mm lens."
    )
    g = lift(g, w, h, method, denoise, detail, steps=steps, prefix=prefix)
    if method == "lanczos":
        g["encodevae"] = node("VAELoader", vae_name="qwen_image_vae.safetensors")
        g[prefix + "lift"]["inputs"]["vae"] = ["encodevae", 0]
    return g


def group(tag, write):
    if tag == "detailer":
        from krea_real_enhance import groups

        return groups(tag, write)
    if tag in ("bodyhigh", "bodysmall", "jersey", "natives"):
        from krea_real_detail import trials

        return trials(tag, write)
    if tag == "fine":
        return {
            "qa": finish(portrait(), 2048, 2560),
            "qb": finish(portrait(), 2048, 2560, "bicubic", 0.13),
        }
    if tag == "openpilot":
        from krea_real_orbit import trials

        return trials(tag, write)
    if tag in ("clean", "hybrid","hero"):
        from krea_real_h3 import controls

        return controls(tag, write)
    if tag == "editqa":
        from krea_real_h3 import compare

        return compare("qa", write)
    if tag == "editpe":
        from krea_real_h3 import compare

        return compare("pe", write, "e")
    if tag in ("frames", "softfit"):
        from krea_real_frame import trials

        return trials(tag, write)
    if tag in ("shoulder", "stress"):
        from krea_real_pose import trials

        return trials(tag, write)
    if tag == "lab":
        return {
            "ph": variant("er_sde", "simple", 8),
            "pi": variant("res_multistep", "beta", 5),
            "pj": variant("er_sde", "simple", 8, 1024, False),
            "pk": variant("euler_ancestral", "simple", 15, 1536, False),
        }
    if tag == "decoder":
        g = portrait()
        g["vae"]["inputs"]["vae_name"] = "qwen_image_vae.safetensors"
        return {"pl": g}
    if tag in ("bust", "profiles"):
        from krea_real_body import trials

        return trials(tag)
    if tag == "portrait":
        return {"pa": portrait(), "pb": portrait(bf=True)}
    if tag == "methods":
        baseline = portrait()
        return {
            "pc": lift(baseline, 1152, 1440, "bislerp", 0.4),
            "pd": lift(baseline, 1152, 1440, "lanczos", 0.4),
            "pe": lift(baseline, 1536, 1920, "lanczos", 0.24),
            "pf": lift(baseline, 1536, 1920, "bicubic", 0.24),
            "pg": portrait(width=1536),
        }
    raise ValueError(tag)


def size(g):
    if "frame" in g:
        return [g["frame"]["inputs"][k] for k in ("width", "height")]
    if (
        "condition" in g
        and g["condition"]["class_type"] == "MiniMaxH3ImageConditioning"
    ):
        return [g["condition"]["inputs"][k] for k in ("width", "height")]
    ref = g["sampler"]["inputs"]["latent_image"][0]
    while g[ref]["class_type"] in ("KSampler", "KSamplerAdvanced", "VAEEncode"):
        n = g[ref]
        ref = n["inputs"][
            "pixels" if n["class_type"] == "VAEEncode" else "latent_image"
        ][0]
    return [g[ref]["inputs"][k] for k in ("width", "height")]


def plan(tag, write):
    if write:
        INPUT.mkdir(exist_ok=True, parents=True)
    graphs = group(tag, write)
    result = {}
    for name, g in graphs.items():
        if not re.fullmatch("[a-z][a-z0-9_]{0,34}", name) or name in result:
            raise ValueError("Check names")
        g["save"]["inputs"]["filename_prefix"] = name
        shape = size(g)
        inputs = {}
        prompts = []
        for k, n in g.items():
            cls = n["class_type"]
            if cls in ("LoadImage", "LoadImageMask"):
                token = n["inputs"]["image"]
                if not re.fullmatch("studyq[a-z0-9_]+[.]png", token):
                    raise ValueError(token)
                inputs[token] = digest(INPUT / token)
            if cls in ("CLIPTextEncode", "MiniMaxH3ImageConditioning"):
                prompts.append(
                    k
                    + "\n\n"
                    + n["inputs"]["text" if cls == "CLIPTextEncode" else "prompt"]
                )
            if "lora" in cls.lower() and cls != "Krea2ControlLoRALoader":
                raise ValueError(cls)
        b = encode(g)
        w, h = shape
        reserve = (
            int(55 + w * h / 42000)
            if "condition" not in g
            else int(145 + w * h / 72000)
        )
        row = dict(
            group=tag,
            graph=sha256(b).hexdigest(),
            size=shape,
            inputs=inputs,
            reserve=reserve,
        )
        exact(ROOT / (name + ".json"), b, write)
        exact(ROOT / (name + ".txt"), ("\n\n".join(prompts) + "\n").encode(), write)
        exact(ROOT / (name + ".plan"), encode(row), write)
        result[name] = row
    return result


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        for n, r in plan(tag, write=True).items():
            print(n, *r["size"], r["graph"][:10], len(r["inputs"]), "inputs")
