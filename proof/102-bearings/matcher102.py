"""Run one local pinned, bidirectional RoMa v2 matcher. No automatic downloads."""

from pathlib import Path
import sys
import hashlib
from time import monotonic
from unittest.mock import patch
from zipfile import ZipFile
import numpy as np

ROMA = "95c9968145c8906b7b59383258e9f73b02853d89"
DINO = "adc254450203739c8149213a7a69d8d905b4fcfa"
ASSETS = {
    "roma.zip": "764b6dfa500920c22df5f3abac3550dc0dfda3953c984f70c06724638230ce03",
    "dino.zip": "0c6a0270fba974a87ee79c5b94a1f7953919458a025128a08c780e8186f83bad",
    "romav2.0.1.pt": "1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7",
}


def sha(file):
    with open(file, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(folder):
    for k, h in ASSETS.items():
        path = folder / k
        if sha(path) != h:
            raise ValueError("Check pinned " + k)
        if path.suffix == ".zip":
            with ZipFile(path) as a:
                for m in a.namelist():
                    if m.endswith(".py") and (folder / m).read_bytes() != a.read(m):
                        raise ValueError("Changed source " + m)


def load(folder, setting="fast"):
    import torch

    if torch.backends.mps.is_available():
        torch.mps.set_per_process_memory_fraction(0.42)
    validate(folder)
    sys.path.insert(0, str(folder / ("RoMaV2-" + ROMA) / "src"))
    from romav2 import RoMaV2
    from romav2.device import device

    local = torch.hub.load

    def hub(repo_or_dir, model, **opt):
        if (
            repo_or_dir != "facebookresearch/dinov3:" + DINO
            or model != "dinov3_vitl16"
            or opt.get("pretrained") != False
            or opt.get("weights") is not None
        ):
            raise ValueError("Unexpected backbone")
        return local(
            str(folder / ("dinov3-" + DINO)),
            model,
            source="local",
            pretrained=False,
            weights=None,
        )

    def weights(url, **opt):
        if (
            url
            != "https://github.com/Parskatt/RoMaV2/releases/download/v2.0.1/romav2.0.1.pt"
        ):
            raise ValueError("Unexpected checkpoint")
        return torch.load(
            folder / "romav2.0.1.pt", weights_only=True, map_location="cpu", mmap=True
        )

    torch.manual_seed(0)
    with patch.object(torch.hub, "load", hub), patch.object(
        torch.hub, "load_state_dict_from_url", weights
    ):
        model = RoMaV2(RoMaV2.Cfg(setting=setting))
    model.bidirectional = True
    return model, dict(
        device=str(device),
        torch=str(torch.__version__),
        setting=setting,
        bidirectional=True,
        stripe=24,
        models=ASSETS,
    )


def stripe(original, rows=24):
    """Split output scanlines only. Each stripe samples the same full second image."""

    def fn(f0, f1, warp, window, b, k, c, r, h, w, device, *args, **kw):
        import torch

        if rows <= 0 or h != f0.shape[2] or h != warp.shape[1]:
            raise ValueError("Check match height")
        parts = []
        for i in range(0, h, rows):
            j = min(i + rows, h)
            parts.append(
                original(
                    f0[:, :, i:j, :],
                    f1,
                    warp[:, i:j],
                    window,
                    b,
                    k,
                    c,
                    r,
                    j - i,
                    w,
                    device,
                    *args,
                    **kw
                )
            )
        return torch.cat(parts, dim=2)

    return fn


def release():
    import torch, gc

    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()
        print(
            "Metal used MiB", torch.mps.driver_allocated_memory() // 1048576, flush=True
        )


def runpair(model, a, b):
    import romav2.local_correlation as lc

    with patch.object(
        lc, "native_torch_local_corr", stripe(lc.native_torch_local_corr)
    ):
        prediction = model.match(a, b)
    result = {
        k: v[0].detach().float().cpu().numpy()
        for k, v in prediction.items()
        if not k.startswith("confidence")
    }
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite prediction")
    return result
