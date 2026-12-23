"""Private, separately restartable shape stages, with no external model-code loads."""

import argparse, json, time
from native import CACHE, torch, check, digest, install, mask_class
from PIL import Image
import numpy as np
from safetensors.torch import load_file, save_file
from trellis2.pipelines.trellis2_image_to_3d import (
    Trellis2ImageTo3DPipeline as Pipeline,
)
from trellis2.pipelines import samplers
from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor
from trellis2.modules.sparse import SparseTensor
from trellis2 import models

SUBJECTS = "mara ivar orla arun ren sanaa lev".split()
SEED = 842
ROOT = CACHE.parents[1]


def config():
    p = CACHE / "shape/pipeline.json"
    check(p)
    return json.loads(p.read_text())["args"]


def model(key):
    item = config()["models"][key]
    folder = CACHE / ("dec" if key == "sparse_structure_decoder" else "shape") / "ckpts"
    prefix = folder / item.split("/")[-1]
    src = prefix.with_suffix(".safetensors")
    cfg = prefix.with_suffix(".json")
    check(src)
    check(cfg)
    desc = json.loads(cfg.read_text())
    instance = getattr(models, desc["name"])(**desc["args"])
    state = load_file(str(src))
    if desc["name"] == "SparseStructureFlowModel" and "rope_phases" not in state:
        # Fixed grid positions computed at construction. This buffer predates
        # persistence in the model checkpoint. All learned keys remain strict.
        state["rope_phases"] = dict(instance.named_buffers())["rope_phases"]
    instance.load_state_dict(state, strict=True)
    return instance.eval()


def sampler(name):
    opt = config()[name]
    return getattr(samplers, opt["name"])(**opt["args"]), opt["params"]


def stage(kind, device, size):
    if kind == "matte":
        from torchvision import transforms

        source = CACHE / "mask/model.safetensors"
        check(source)
        cls, opts = mask_class()
        mask = cls(config=opts(bb_pretrained=False)).eval()
        mask.load_state_dict(load_file(str(source)), strict=True)
        mask.to(device)
        transform = transforms.Compose(
            [
                transforms.Resize((1024, 1024)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

        def segment(inp, out):
            im = Image.open(inp).convert("RGB")
            if max(im.size) > 1024:
                im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            score = (
                mask(transform(im).unsqueeze(0).to(device))[-1]
                .sigmoid()
                .cpu()
                .squeeze()
            )
            if not torch.isfinite(score).all():
                raise ValueError("Nonfinite matte")
            alpha = transforms.ToPILImage()(score).resize(im.size)
            im.putalpha(alpha)
            im.save(out.parent / "matte.png")
            prepared = Pipeline().preprocess_image(im)
            prepared.save(out, format="PNG")
            return {"alpha": round(float(score.mean()), 5), "width": prepared.width}

        return segment
    if kind == "cond":
        check(CACHE / "dino/config.json")
        check(CACHE / "dino/model.safetensors")
        fn = DinoV3FeatureExtractor(str(CACHE / "dino"), size)
        fn.to(device)

        def condition(inp, out):
            x = fn([Image.open(inp).convert("RGB")]).cpu().contiguous()
            if not x.isfinite().all() or x.shape[-1] != 1024:
                raise ValueError("Conditioning features")
            save_file({"cond": x}, str(out))
            return {
                "tokens": x.shape[1],
                "rms": round(float(x.square().mean().sqrt()), 4),
            }

        return condition
    if kind == "coarse":
        smp, params = sampler("sparse_structure_sampler")
        pipe = Pipeline(
            {
                key: model(key)
                for key in ["sparse_structure_flow_model", "sparse_structure_decoder"]
            },
            sparse_structure_sampler=smp,
            sparse_structure_sampler_params=params,
            low_vram=True,
        )
        pipe.to(device)

        def sample(inp, out):
            x = load_file(str(inp))["cond"].to(device)
            torch.manual_seed(SEED)
            coords = pipe.sample_sparse_structure(
                dict(cond=x, neg_cond=torch.zeros_like(x)), size // 16
            )
            if not 100 <= len(coords) <= 60000:
                raise ValueError(f"Invalid number of cells {len(coords)}")
            save_file(
                {"coords": coords.cpu().contiguous(), "random": torch.get_rng_state()},
                str(out),
            )
            return {"count": len(coords)}

        return sample
    if kind == "latent":
        smp, params = sampler("shape_slat_sampler")
        key = "shape_slat_flow_model_" + str(size)
        flow = model(key)
        pipe = Pipeline(
            {key: flow},
            shape_slat_sampler=smp,
            shape_slat_sampler_params=params,
            shape_slat_normalization=config()["shape_slat_normalization"],
            low_vram=True,
        )
        pipe.to(device)

        def encode(inp, out):
            data = load_file(str(inp))
            x = load_file(str(inp.parent / f"cond{size}.safetensors"))["cond"].to(
                device
            )
            torch.set_rng_state(data["random"])
            s = pipe.sample_shape_slat(
                dict(cond=x, neg_cond=torch.zeros_like(x)),
                flow,
                data["coords"].to(device),
            )
            f = s.feats.cpu().contiguous()
            if not torch.isfinite(f).all():
                raise ValueError("SLAT")
            save_file({"feats": f, "coords": s.coords.cpu().contiguous()}, str(out))
            return {"rms": round(float(f.square().mean().sqrt()), 4)}

        return encode
    if kind == "mesh":
        pipe = Pipeline(
            {"shape_slat_decoder": model("shape_slat_decoder")}, low_vram=True
        )
        pipe.to(device)

        def decode(inp, out):
            data = load_file(str(inp))
            x = SparseTensor(
                feats=data["feats"].to(device), coords=data["coords"].to(device)
            )
            meshes, _ = pipe.decode_shape_slat(x, size)
            v = meshes[0].vertices.float().cpu().numpy()
            f = meshes[0].faces.int().cpu().numpy()
            if (
                not np.isfinite(v).all()
                or len(f) < 1000
                or f.min() < 0
                or f.max() >= len(v)
            ):
                raise ValueError("Mesh indices")
            with out.open("wb") as handle:
                np.savez(handle, v=v, f=f)
            return {"vertices": len(v), "faces": len(f)}

        return decode
    raise ValueError(kind)


def equal_crop(n):
    from PIL import ImageChops

    parent = CACHE / n
    src = parent / "matte.png"
    img = Image.open(src)
    points = ROOT / ".cache/take84" / n / "front.points.json"
    eyes = np.array(json.loads(points.read_text())["points"])[[468, 473], :2]
    eyes *= img.width / Image.open(points.with_name("front.png")).width
    x, y = eyes.mean(0)
    mm = (eyes[1, 0] - eyes[0, 0]) / 62.5
    left, top = x - 125 * mm, y - 115 * mm
    extent = 250 * mm
    crop = img.transform(
        (1024, 1024),
        Image.Transform.EXTENT,
        (left, top, left + extent, top + extent),
        Image.Resampling.BICUBIC,
    )
    alpha = np.array(crop.getchannel("A"))
    edge = (np.arange(1024) + 0.5) * 250 / 1024 - 115
    alpha = np.uint8(np.round(alpha * np.clip(126.5 - edge[:, None], 0, 1)))
    # In the shared gauge, trim lower shoulders and keep a narrow margin.
    rgb = ImageChops.multiply(
        crop.convert("RGB"), Image.fromarray(alpha).convert("RGB")
    )
    out = parent / "gauge"
    out.mkdir(exist_ok=True)
    rec = dict(
        input=digest(points.with_name("front.png")),
        points=digest(points),
        matte=digest(src),
        seed=SEED,
        stage="gauge",
    )
    if (out / "input.json").is_file():
        prior = json.loads((out / "input.json").read_text())
        if prior != {**rec, "output": digest(out / "input.png")}:
            raise ValueError("Stale gauge")
        if np.any(np.asarray(rgb) != np.asarray(Image.open(out / "input.png"))):
            raise ValueError("Gauge settings changed")
        return
    rgb.save(out / "input.png")
    (out / "input.json").write_text(
        json.dumps({**rec, "output": digest(out / "input.png")}, indent=2)
    )


def paths(n, size, gauge=False):
    d = CACHE / n
    if gauge:
        equal_crop(n)
        d = d / "gauge"
    d.mkdir(exist_ok=True, parents=True)
    return [
        ROOT / ".cache/take84" / n / "front.png",
        d / "input.png",
        d / f"cond{size}.safetensors",
        d / f"coarse{size}.safetensors",
        d / f"latent{size}.safetensors",
        d / f"mesh{size}.npz",
    ]


def ensure_record(p, src):
    report = json.loads(p.with_suffix(".json").read_text())
    if (
        report["input"] != digest(src)
        or report["output"] != digest(p)
        or report["seed"] != SEED
    ):
        raise ValueError(f"Stale {p}")


@torch.inference_mode()
def run(args):
    install()
    device = torch.device(args.device)
    order = ["matte", "cond", "coarse", "latent", "mesh"]
    idx = order.index(args.stage)
    workers = None
    for name in args.people:
        trail = paths(name, args.size, args.gauge)
        for i in range(idx):
            ensure_record(trail[i + 1], trail[i])
        src, p = trail[idx : idx + 2]
        if p.exists() and p.with_suffix(".json").exists():
            ensure_record(p, src)
            print(name, args.stage, "verified cached result", flush=True)
            continue
        if workers is None:
            start = time.monotonic()
            workers = stage(args.stage, device, args.size)
            print(
                "loaded",
                args.stage,
                round(time.monotonic() - start, 2),
                "seconds",
                flush=True,
            )
        t = time.monotonic()
        part = p.with_suffix(".part")
        extra = workers(src, part)
        part.replace(p)
        if device.type == "mps":
            torch.mps.synchronize()
        record = dict(
            input=digest(src),
            output=digest(p),
            device=args.device,
            stage=args.stage,
            seed=SEED,
            seconds=round(time.monotonic() - t, 3),
            **extra,
        )
        p.with_suffix(".json").write_text(json.dumps(record, indent=2))
        print(name, args.stage, record["seconds"], extra, flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["matte", "cond", "coarse", "latent", "mesh"])
    parser.add_argument("people", nargs="+", choices=SUBJECTS)
    parser.add_argument("--gauge", action="store_true")
    parser.add_argument("--size", type=int, choices=[512, 1024], default=512)
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    run(parser.parse_args())
