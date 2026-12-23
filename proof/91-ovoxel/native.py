"""Local-only Apple Silicon runtime for the geometry part of TRELLIS.2."""

from provision import CACHE, check
from pathlib import Path
import sys, os, hashlib

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    THRUM_OFFLINE="1",
    PYTORCH_ENABLE_MPS_FALLBACK="1",
    ATTN_BACKEND="sdpa",
    SPARSE_ATTN_BACKEND="sdpa",
    SPARSE_CONV_BACKEND="none",
)
APPLE = CACHE / "native/apple"
sys.path[:0] = [
    str(p)
    for p in (
        CACHE / "lib",
        CACHE.parent / "marcus89/lib",
        APPLE / "TRELLIS.2",
        APPLE / "stubs",
        CACHE / "native/utils",
        CACHE,
    )
]
import numpy as np
import torch


def digest(file):
    with Path(file).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def index_table(coords, max_offset):
    """Integer key for each sparse site. Padding keeps neighbours in separate rows."""
    order = np.ascontiguousarray(coords, dtype=np.int64)
    box = order.max(0) + 1 + 2 * max_offset
    scale = np.cumprod(np.r_[1, box[:0:-1]])[::-1]
    ids = order @ scale
    perm = ids.argsort()
    sorted_ids = ids[perm]
    if np.any(np.diff(sorted_ids) == 0):
        raise ValueError("Duplicate sparse coordinates")

    def lookup(offset):
        probes = ids + offset @ scale[-3:]
        j = np.searchsorted(sorted_ids, probes).clip(max=len(ids) - 1)
        valid = sorted_ids[j] == probes
        return np.where(valid, perm[j], len(perm))

    return lookup


def conv(layer, x):
    """Visit each output once. Bound im2col memory even for the final 1024 grid."""
    co, kz, ky, kx, ci = layer.weight.shape
    key = f"thrum-neighbours-{kz}-{ky}-{kx}-{layer.dilation}"
    table = x.get_spatial_cache(key)
    feats = x.feats
    if table is None:
        offsets = (
            np.indices((kz, ky, kx)).reshape(3, -1).T - np.array((kz, ky, kx)) // 2
        ) * layer.dilation
        lookup = index_table(x.coords.cpu().numpy(), np.abs(offsets).max())
        table = np.column_stack([lookup(d).astype(np.int32) for d in offsets])
        table = torch.from_numpy(table).to(feats.device)
        x.register_spatial_cache(key, table)
    # Feature rows and the kernel are both in (z, y, x, channel) order.
    weight = layer.weight.reshape(co, -1)
    width = weight.shape[1]
    padded = torch.cat([feats, feats.new_zeros(1, ci)])
    result = feats.new_empty(len(feats), co)
    step = max(1, (32 << 20) // (width * feats.element_size()))
    for i in range(0, len(feats), step):
        batch = table[i : i + step]
        selected = torch.index_select(padded, 0, batch.flatten()).reshape(
            len(batch), width
        )
        result[i : i + len(batch)] = torch.nn.functional.linear(
            selected, weight, layer.bias
        )
    return x.replace(result)


def install():
    from trellis2.modules.sparse.conv import conv_none

    conv_none.sparse_conv3d_forward = conv


def mask_class():
    check(CACHE / "mask/BiRefNet_config.py")
    check(CACHE / "mask/birefnet.py")
    from mask.birefnet import BiRefNet, BiRefNetConfig

    return BiRefNet, BiRefNetConfig


def test(device):
    import trellis2.modules.sparse as sp
    from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline
    from trellis2.modules.sparse.conv import conv_none
    from trellis2.models import FlexiDualGridVaeDecoder

    print(
        Trellis2ImageTo3DPipeline.__name__,
        FlexiDualGridVaeDecoder.__name__,
        mask_class()[0].__name__,
        flush=True,
    )
    torch.manual_seed(20)
    pts = torch.nonzero(torch.rand(2, 7, 6, 9) > 0.63)
    fi = torch.randn(len(pts), 8)
    for kernel, dilation in [(1, 1), (3, 1), (3, 2)]:
        layer = sp.SparseConv3d(8, 12, kernel, dilation=dilation)
        x = sp.SparseTensor(fi, pts.int())
        expected = conv_none.sparse_conv3d_forward(layer, x).feats
        # Compare both implementations with a true dense conv3d in native coordinates.
        grid = torch.zeros(2, 7, 6, 9, 8)
        grid[tuple(pts.T)] = fi
        y = torch.nn.functional.conv3d(
            grid.permute(0, 4, 1, 2, 3),
            layer.weight.permute(0, 4, 1, 2, 3),
            layer.bias,
            padding=kernel // 2 * dilation,
            dilation=dilation,
        )
        ref = y.permute(0, 2, 3, 4, 1)[tuple(pts.T)]
        torch.testing.assert_close(expected, ref)
        layer = layer.to(device)
        inp = sp.SparseTensor(fi.to(device), pts.int().to(device))
        for _ in range(2):
            observed = conv(layer, inp).feats.cpu()
            torch.testing.assert_close(observed, ref, rtol=1e-4, atol=1e-5)
        print(
            device,
            kernel,
            dilation,
            len(pts),
            float((observed - ref).abs().max().detach()),
            flush=True,
        )
    print("Sparse geometry checks passed")


if __name__ == "__main__":
    test(sys.argv[1] if len(sys.argv) > 1 else "cpu")
