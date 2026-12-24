"""Compile a Comfy graph without loading weights, making requests or sampling."""

from pathlib import Path
import argparse
from cache100 import STORE, HERE, exact, encode
from original import node, krea
from closeup import text as portrait
from one100 import text as fitting
from edit import h3, BALD, FEATURES, POSE, STUDIO
from turn100 import SIZE, LENS, SAME, camera, say
from fields100 import VIEWS, PINS
from take_two import ADHESIVE, KEEP, EXACT


def brief(view, profile=False):
    if view == "front":
        return say(
            "The 36-year-old woman in <Picture 1> is <Subject 1>. Use her as the guide to body proportions. <Picture 2> specifies the face of <Subject 1>.",
            "Use <Picture 3> to preserve the precise projection of her chest, waist and hips in profile."
            if profile
            else "",
            "Make one straight-on full-length photograph of <Subject 1> facing the camera in a symmetrical A-pose.",
            POSE,
            EXACT,
            BALD,
            FEATURES,
            "Mouth closed, expression neutral.",
            ADHESIVE,
            LENS,
            STUDIO,
        )
    return say(
        "The adult woman in <Picture 1> is <Subject 1>. Make a single new full-length photograph of <Subject 1> with precisely the same body, stance and face.",
        camera(view),
        SAME,
        "Her elbows stay straight, all her fingers apart, and her head, shoulders, hips, hands and feet fixed relative to one another.",
        KEEP,
        "A distant telephoto lens, the entire figure inside the frame."
        if view in ("high", "low")
        else LENS,
        STUDIO,
    )


def insert(graph, prefix, nodes, refs=None, shared=()):
    """Scope node IDs, including linked ports, before combining the three models."""
    names = {
        k: (prefix.split("_", 1)[0] if k in shared else prefix) + "_" + k for k in nodes
    }
    names.update(refs or {})
    for k, item in nodes.items():
        if k == "save" or k in (refs or {}):
            continue
        incoming = {
            t: [names[v[0]], v[1]] if isinstance(v, list) else v
            for t, v in item["inputs"].items()
        }
        key = names[k]
        entry = node(item["class_type"], **incoming)
        if key in graph and graph[key] != entry:
            raise ValueError("Incompatible shared weights or parameters")
        graph[key] = entry
    return names["decode"]


def trellis():
    """Shape only. DINO and BiRefNet receive images, structure and shape get their own latents."""
    g = {}

    def add(key, kind, **args):
        g[key] = node(kind, **args)
        return [key, 0]

    rgb = ["front", 0]
    bg = add(
        "matte_net",
        "LoadBackgroundRemovalModel",
        bg_removal_name="birefnet.safetensors",
    )
    mask = add(
        "foreground",
        "RemoveBackground",
        bg_removal_model=bg,
        image=rgb,
        resolution=1024,
    )
    crop = add(
        "crop",
        "ImageCropToMask",
        images=rgb,
        masks=mask,
        width=1024,
        height=1024,
        pad_factor=1.0,
        grow_mask=0,
        background="#000000",
    )
    dino = add("dino", "CLIPVisionLoader", clip_name="dino_v3_vit_l.safetensors")
    positive = add(
        "embedding", "Trellis2Conditioning", clip_vision_model=dino, image=crop
    )
    negative = ["embedding", 1]
    core = add(
        "tr_model",
        "UNETLoader",
        unet_name="trellis_2_int8_convrot.safetensors",
        weight_dtype="default",
    )
    vae = add("tr_vae", "VAELoader", vae_name="trellis_2_shape_vae_bf16.safetensors")

    def guide(name, start, mult):
        cfg = add(
            name + "_cfg",
            "CFGOverride",
            model=core,
            cfg=1.0,
            start_percent=start,
            end_percent=1.0,
        )
        return add(name + "_gain", "RescaleCFG", model=cfg, multiplier=mult)

    a = add(
        "structure_schedule",
        "ModelSamplingSD3",
        model=guide("structure", 0.667, 0.7),
        shift=5.0,
    )
    b = guide("shape", 0.769, 0.5)
    empty = add("grid", "EmptyTrellis2LatentStructure", batch_size=1)

    def sample(name, model, cond, uncond, latent, seed, steps):
        return add(
            name,
            "KSampler",
            model=model,
            positive=cond,
            negative=uncond,
            latent_image=latent,
            seed=seed,
            steps=steps,
            cfg=7.5,
            sampler_name="euler",
            scheduler="normal",
            denoise=1.0,
        )

    grid = sample("structure", a, positive, negative, empty, 56, 12)
    voxel = add(
        "voxels", "VaeDecodeStructureTrellis2", vae=vae, samples=grid, resolution="32"
    )
    shape = add(
        "shape_inputs",
        "Trellis2ShapeStage",
        positive=positive,
        negative=negative,
        voxel=voxel,
    )
    latent = sample("shape", b, shape, ["shape_inputs", 1], ["shape_inputs", 2], 42, 20)
    mesh = add("mesh", "VaeDecodeShapeTrellis", samples=latent, vae=vae)
    add("save_mesh", "SaveGLB", mesh=mesh, filename_prefix="thrum/shape/volume")
    return g


def compile_flow(source="references", *, turn=False, profile=False):
    if source not in ("references", "prompts", "replay"):
        raise ValueError(source)
    if source == "replay" and profile:
        raise ValueError("Replay has no conditioning images")
    g = {}

    def load(k):
        g[k] = node("LoadImage", image=k + ".png")

    def pin(view, src):
        g[view] = node("ThrumPlate", image=[src, 0], view=view)

    if source != "replay":
        for tag in ("body", "portrait", "profile") if profile else ("body", "portrait"):
            if source == "references":
                load(tag)
            else:
                face = tag == "portrait"
                text = (
                    portrait("front")
                    if face
                    else fitting("side" if tag == "profile" else "turn")
                )
                plan = krea(
                    text, (2048, 2560) if face else (1344, 2112), 707, 12 if face else 8
                )
                plan["clip"]["inputs"]["device"] = "default"
                pin(tag, insert(g, "krea_" + tag, plan, shared=("base", "clip", "vae")))
    cameras = VIEWS if turn else ("front",)
    for view in cameras:
        if source == "replay":
            name = "saved_" + view
            load(name)
            pin(view, name)
        else:
            refs = (
                ["front"]
                if view != "front"
                else ["body", "portrait"] + (["profile"] if profile else [])
            )
            bindings = {f"src{i + 1}": k for i, k in enumerate(refs)}
            plan = h3(brief(view, profile), refs, SIZE)
            # The GUI starts with image_0. The backend enumerates connected
            # slots in numerical order and labels the first as <Picture 1>.
            sockets = plan["condition"]["inputs"]
            for i in range(len(refs)):
                sockets[f"images.image_{i}"] = sockets.pop(f"images.image_{i + 1}")
            # All other camera edits take the front directly, never an edited neighbour.
            pin(
                view,
                insert(
                    g,
                    "h3_" + view,
                    plan,
                    bindings,
                    ("base", "clip", "vae", "algorithm", "schedule", "noise"),
                ),
            )
    g["fields"] = node("ThrumFields", **{k: [k, 1] for k in cameras})
    g.update(trellis())
    audit(g)
    return g


def audit(g):
    """Comfy's LATENT and VAE types are shared across incompatible model families."""

    def expect(name, **ports):
        for port, value in ports.items():
            if g[name]["inputs"].get(port) != value:
                raise ValueError(f"{name}.{port} must use {value}")

    for k, item in g.items():
        kind = item["class_type"]
        for p, v in item["inputs"].items():
            if isinstance(v, list) and v[0] not in g:
                raise ValueError(f"Dangling {k}.{p}")
        if kind == "VAEDecode":
            prefix = k.removesuffix("_decode")
            family = prefix.split("_")[0]
            expect(k, vae=[family + "_vae", 0], samples=[prefix + "_sampler", 0])
            if family == "h3":
                expect(prefix + "_condition", clip=["h3_clip", 0], vae=["h3_vae", 0])
                expect(
                    prefix + "_sampler",
                    latent_image=[prefix + "_condition", 1],
                    guider=[prefix + "_guide", 0],
                )
                expect(
                    prefix + "_guide",
                    model=["h3_base", 0],
                    conditioning=[prefix + "_condition", 0],
                )
            else:
                expect(
                    prefix + "_sampler",
                    model=["krea_base", 0],
                    latent_image=[prefix + "_latent", 0],
                )
    for key, name in {
        "krea_vae": "wan_2.1_vae.safetensors",
        "h3_vae": "minimax_h3_image_vae_fp16.safetensors",
        "tr_vae": "trellis_2_shape_vae_bf16.safetensors",
    }.items():
        if key in g:
            expect(key, vae_name=name)
    if "h3_vae" in g:
        refs = ["body", "portrait"] + (["profile"] if "profile" in g else [])
        expect(
            "h3_front_condition",
            **{f"images.image_{i}": [tag, 0] for i, tag in enumerate(refs)},
        )
    for view in g["fields"]["inputs"]:
        expect("fields", **{view: [view, 1]})
        expected = "h3_" + view + "_decode" if "h3_vae" in g else "saved_" + view
        expect(view, image=[expected, 0], view=view)
        if view != "front" and "h3_vae" in g:
            expect("h3_" + view + "_condition", **{"images.image_0": ["front", 0]})
    for k, n in trellis().items():
        if g[k] != n:
            raise ValueError("Unexpected geometry path at " + k)
    return True


def numeric(g):
    ids = {k: str(i + 1) for i, k in enumerate(g)}
    nodes = {
        ids[k]: dict(
            class_type=n["class_type"],
            inputs={
                p: ([ids[v[0]], v[1]] if isinstance(v, list) else v)
                for p, v in n["inputs"].items()
            },
            _meta=dict(title=k),
        )
        for k, n in g.items()
    }
    return nodes, ids


def package(out):
    dst = out / "custom_nodes/thrum_capture"
    exact(dst / "__init__.py", (HERE / "fields100.py").read_bytes())
    exact(dst / PINS.name, PINS.read_bytes())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--source", choices=["references", "prompts", "replay"], default="references"
    )
    cli.add_argument("--turn", action="store_true")
    cli.add_argument("--profile", action="store_true")
    cli.add_argument("--out", type=Path, default=STORE / "flow")
    args = cli.parse_args()
    graph = compile_flow(args.source, turn=args.turn, profile=args.profile)
    name = (
        args.source
        + ("_profile" if args.profile else "")
        + ("_turn" if args.turn else "")
    )
    target = exact(args.out / (name + ".api.json"), encode(numeric(graph)[0]))
    package(args.out)
    print(target, len(graph), "nodes • offline")
