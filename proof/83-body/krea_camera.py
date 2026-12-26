"""Generate fixed, independent Krea camera tests. No network or paid replay.

The pose template supplies framing and foreshortening only. No observation or
mesh is inferred from that template. All references use one fixed front.
"""

import json
from functools import lru_cache
import numpy as np
from PIL import Image

from krea_review import HOME, INPUT, verify, digest
from krea_portrait import node, read, write, BF, QW
from krea_open import VIEWS
from h3_pose_study import source, scene, body, POSES, raster, interp
from h3 import HERE


CAMERAS = tuple(VIEWS)[:10]
HEAD = np.array([0.0, 7.31, 0.61])
LORA = "krea2_anygles_rank32.safetensors"
ADAPTER = "87a0f39574ecfdedaf26e84e19fcbd7379ba0897"
NODESET = "92d8ed712aabd1000768465c4dba55e1e94a8ab0"
HASHES = {
    "__init__.py": "4c0f96b0f0006df5a559d09d44b8d521a32d7992383223310b5ba2a3f88e3e42",
    "anygles.py": "2cb46ea5b383089e95cc3f3f5ef4fdd39cb85a8e33a2a38146a50aa2731da98e",
    "krea2_anygles_core.py": "b62559e7961170c7f4777e1ad6c171a7ba7eaf656913c767f20d62a88e9e7b14",
    "nodes.py": "9709835b587d3fbe2230d454ae880d588ed375957d4ffbedd67e4f663d726f86",
    "sam3d_normal.py": "942eebfd73550443a04cdcf7b1c26e76757e79065a6777431ba87f518e25ee1a",
}


def lock(*, with_depth=False):
    # Keep the original stock model and text encoder. Camera guides are local.
    # The SAM node is never instantiated. No third-party mesh weights required.
    base = json.loads((HERE / "krea.json").read_text())
    keep = {
        k: v
        for k, v in base.items()
        if k.split("/")[-1]
        in (BF, QW, "krea2_turbo_fp8_scaled.safetensors", "wan_2.1_vae.safetensors")
    }
    if len(keep) != 4:
        raise ValueError("Check original model pins")
    if with_depth:
        # Optional local hand and foot experiment, never in the pose replays.
        extra = {
            k: v
            for k, v in base.items()
            if k.startswith("custom_nodes/depth/")
            or k == "loras/depth-control-lora.safetensors"
        }
        if len(extra) != 3:
            raise ValueError("Check depth adapter pins")
        keep.update(extra)
    for name, sha in HASHES.items():
        keep["custom_nodes/anygles/" + name] = [
            f"https://raw.githubusercontent.com/alexw5702-afk/krea2-anygles/{NODESET}/{name}",
            sha,
        ]
    keep["loras/" + LORA] = [
        f"https://huggingface.co/yijunwang2/krea2-anygles/resolve/{ADAPTER}/{LORA}",
        "248a2a6523da416bbde1846b9192c5f94b2cfe0192a0d5ba4b65b83085631ce9",
    ]
    return keep


@lru_cache(maxsize=1)
def mannequin():
    xyz, _ = body(*POSES["open"])
    tri = source()[1]
    import trimesh

    mesh = trimesh.Trimesh(xyz, tri, process=False)
    return xyz, tri, np.asarray(mesh.vertex_normals)


def project(view, head):
    xyz, _, _ = mannequin()
    cam, q, w, h = scene(xyz, VIEWS[view], 5632)
    c = cam.project(HEAD)
    box = [0, 0, w, h]
    if head:
        size = 1248 * cam.scale / 469.0825924881
        # Square pixels and the same character-space scale from every view.
        width = 4 * round(size / 4)
        height = width * 5 // 4
        x, y = np.rint(c[:2] - [width / 2, height / 2]).astype(int)
        box = [int(x), int(y), int(x + width), int(y + height)]
    return cam, q, box


def fused(view, head, width, mode="gamma", *, clamp=False, geometry=None):
    """Pack camera x, camera y (down), and relative nearness per Anygles."""
    xyz, tri, n = mannequin()
    cam, q, (x, y, u, v) = project(view, head)
    if geometry is not None:
        if not head:
            raise ValueError("Facial adjustment only")
        xyz, tri, n = geometry
        q = cam.project(xyz)
    height = width * (5 if head else 6) // 4
    if height * (u - x) != width * (v - y):
        raise ValueError("Anisotropic camera")
    if clamp:
        y = max(0, y)
    q[:, :2] = (q[:, :2] - [x, y]) * width / (u - x)
    hit, bar, z = raster(q, tri, width, height)
    mask = hit >= 0
    if not mask.any():
        raise ValueError(view)
    colours = (n @ cam.R.T)[:, :2] * [1, -1]
    rgb = np.zeros((height, width, 3), "uint8")
    rg = interp(np.clip((colours + 1) * 0.5, 0, 1), tri, hit, bar)[mask]
    if mode == "gamma":
        rg = rg ** (1 / 2.2)
    elif mode != "linear":
        raise ValueError(mode)
    low, high = np.percentile(z[mask], [2, 98])
    rgb[mask, :2] = np.rint(rg * 255)
    rgb[mask, 2] = np.rint(255 * np.clip((z[mask] - low) / (high - low), 0, 1))
    return Image.fromarray(rgb)


@lru_cache(maxsize=6)
def reference(name, head, width):
    path = HOME / (name + ".png")
    if path.with_suffix(".sent").exists():
        verify(name)
    elif digest(path) != json.loads(path.with_suffix(".review").read_text())["photo"]:
        raise ValueError(name)
    src = Image.open(path).convert("RGB")
    if head:
        if name == "controlfront" and src.size == (768, 1152):
            rect = tuple(np.array(project("front", True)[2]) * src.width / 5632)
            return src.resize(
                (width, width * 5 // 4), Image.Resampling.LANCZOS, box=rect
            )
        if src.size != (5632, 8448):
            raise ValueError("Wrong front")
        src = src.crop(project("front", True)[2])
    return src.resize(
        (width, width * (5 if head else 6) // 4), Image.Resampling.LANCZOS
    )


def save(name, pic):
    path = INPUT / (name + ".png")
    if path.exists():
        with Image.open(path) as old:
            if (
                old.mode != pic.mode
                or old.size != pic.size
                or old.tobytes() != pic.tobytes()
            ):
                raise ValueError("Refusing to overwrite " + str(path))
    else:
        pic.save(path)
    return node("LoadImage", image=path.name)


def instruction(view, extra):
    yaw, tilt = VIEWS[view]
    text = f"Same figure. Move the camera {(-yaw) % 360} degrees to the left relative to the input view."
    if tilt:
        text += f" Move the camera {abs(tilt)} degrees {'downward' if tilt < 0 else 'upward'} relative to the input view."
    return (text + " " + extra).strip()


BRIEF = (
    "The same completely bald, hairless adult woman, bare eyebrows and eyelids, soft smile, "
    "fine scattered freckles. She wears a matte opaque cobalt blue one-piece racing swimsuit. "
    "Very even flat illumination from all directions. Uniform light grey background."
)
PORTRAIT = (
    "The same completely bald young adult with green eyes, bare brow ridges, bare eyelid margins, "
    "fine freckles over the entire scalp, ears free of jewellery, closed mouth and a slight smile. "
    "Fully dressed in blue. Flat diffuse lighting. Grey background."
)


def plan(
    prefix,
    view,
    *,
    head=False,
    w=1024,
    ref="flatview",
    edge=384,
    gain=1.0,
    mode="gamma",
    extra=None,
    seed=707,
    wan=False,
    steps=8,
    spatial=None,
    context=None,
    denoise=1.0,
):
    if view not in CAMERAS or w % 64:
        raise ValueError("Check the registered camera")
    h = w * (5 if head else 6) // 4
    field = "head" if head else "body"
    g = read("labsoft")
    g["source"] = save(f"studyref{ref}{field}{w}", reference(ref, head, w))
    guide = f"studya{mode}{field}{view}{w}"
    g["guide"] = save(guide, fused(view, head, w, mode))
    g["latent"] = node("EmptySD3LatentImage", width=w, height=h, batch_size=1)
    g["vae"] = node("VAELoader", vae_name=QW)
    g["adapter"] = node(
        "Krea2AnyglesLoadLoRA", model=["base", 0], lora_name=LORA, strength=gain
    )
    g["positive"] = node(
        "Krea2AnyglesEncode",
        clip=["clip", 0],
        vae=["vae", 0],
        prompt=instruction(
            view, (PORTRAIT if head else BRIEF) if extra is None else extra
        ),
        source=["source", 0],
        target_normal=["guide", 0],
        reference_max_edge=edge,
        vlm_reference=True,
    )
    g["patch"] = node(
        "Krea2AnyglesModelPatch",
        model=["adapter", 0],
        anygles_control=["positive", 1],
        anygles_projection=["adapter", 1],
        kv_cache=True,
    )
    if spatial is not None:
        # The adapter's second output packages an independent scale for the
        # spatial projection. Keep the low-rank weights on the first branch.
        g["space"] = node(
            "Krea2AnyglesLoadLoRA", model=["base", 0], lora_name=LORA, strength=spatial
        )
        g["patch"]["inputs"]["anygles_projection"] = ["space", 1]
    g["negative"] = node("CLIPTextEncode", clip=["clip", 0], text="")
    g["sampler"]["inputs"].update(seed=seed, steps=steps, model=["patch", 0])
    if context is not None:
        # A crop of the *same* independently sampled whole photograph can
        # initialise a detail pass. Never use another generated angle as input.
        if not head or not context.endswith(view) or not 0 < denoise < 1:
            raise ValueError("Check detail camera")
        verify(context)
        src = Image.open(HOME / (context + ".png")).convert("RGB")
        bounds = np.array(project(view, True)[2]) * src.width / 5632
        bounds[3] -= min(0, bounds[1])
        bounds[1] = max(0, bounds[1])
        region = src.resize((w, h), Image.Resampling.LANCZOS, box=tuple(bounds))
        g["start"] = save(f"studyfirst{context}{w}", region)
        g["latent"] = node("VAEEncode", pixels=["start", 0], vae=["vae", 0])
        g["sampler"]["inputs"]["denoise"] = denoise
    if wan:
        g["wan"] = read("labsoft")["vae"]
        g["decode"]["inputs"]["vae"] = ["wan", 0]
    write(prefix + view, g)
    return prefix + view


def pilot():
    tests = []
    for view in ("quarter", "lowleft", "profile"):
        tests.append(plan("turn", view))
        tests.append(plan("face", view, head=True))
    for name, kw in [
        ("larger", dict(edge=768)),
        ("raw", dict(ref="shapeview")),
        ("short", dict(extra="")),
        ("lin", dict(mode="linear")),
    ]:
        tests.append(plan(name, "quarter", head=True, **kw))
    return tests


BELOW = (
    "The lens is far below the chin and looks up at the underside of the jaw and nostrils. "
    "The same completely hairless woman, clean bare skin, unadorned eyelids. Her near shoulder "
    "in an opaque blue swimsuit fills the bottom right corner. Flat even illumination."
)


def stronger():
    tests = []
    for k, o in (
        ("force", dict(spatial=1.38)),
        ("deep", dict(spatial=1.7)),
        ("aim", dict(edge=624, extra=BELOW, spatial=1.4)),
        ("lean", dict(mode="linear", extra=BELOW, edge=512)),
    ):
        tests.append(plan(k, "lowleft", head=True, **o))
    for k in ("lowleft", "quarter"):
        tests.append(plan("stance", k, spatial=1.41))
    for name, args in [
        ("plain", dict(edge=576, extra="")),
        (
            "smooth",
            dict(
                edge=624,
                extra="Same young adult with clear pale skin, alopecia universalis, smooth eyelids, soft even light, opaque blue shirt.",
            ),
        ),
        ("wan", dict(edge=624, wan=True)),
    ]:
        tests.append(plan(name, "quarter", head=True, w=1280, **args))
    return tests


def local():
    tests = []
    for view in ("lowleft", "quarter", "profile"):
        for prefix, d in [("local", 0.32), ("retake", 0.53)]:
            tests.append(
                plan(
                    prefix,
                    view,
                    head=True,
                    w=1024,
                    edge=640,
                    context="turn" + view,
                    denoise=d,
                    extra="Same fully clothed woman with smooth hairless skin, blue shirt, soft diffuse light.",
                    wan=True,
                )
            )
    for name in ("lowleft", "quarter"):
        tests.append(plan("exact", name, spatial=0.78, edge=544, w=1408))
    return tests


if __name__ == "__main__":
    print(" ".join(pilot()))
