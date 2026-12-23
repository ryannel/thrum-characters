"""Small CPU backend for the three operations used in MoGe-3's sparse refiner.
Only supports the pinned model's inference shapes. No compiled extension needed.
"""

import itertools, sys, types
import numpy as np
import torch
from torch import nn


def neighbours(coords, shape):
    # One padded cell on either side keeps a linear offset from wrapping.
    dims = np.array(shape[1:4], dtype=np.int64) + 2
    z, y, x = 1, dims[2], dims[2] * dims[1]
    ids = coords.numpy() @ np.array([x * dims[0], x, y, z])
    order = np.argsort(ids)
    keys = ids[order]
    result = []
    for offset in itertools.product((-1, 0, 1), repeat=3):
        q = ids + np.dot(offset, [x, y, z])
        idx = keys.searchsorted(q).clip(max=len(keys) - 1)
        dst = np.flatnonzero(keys[idx] == q)
        result.append((torch.from_numpy(dst), torch.from_numpy(order[idx[dst]])))
    return result


class Conv(nn.Module):
    def __init__(self, c, d, k, algorithm=None):
        super().__init__()
        assert k == 3
        self.weight = nn.Parameter(torch.empty(d, k, k, k, c))
        self.bias = nn.Parameter(torch.empty(d))

    def forward(self, h, coords, shape, neighbor_cache=None):
        pairs = neighbor_cache or neighbours(coords, shape)
        out = self.bias.expand(len(h), -1).clone()
        for w, (dst, src) in zip(self.weight.flatten(1, 3).unbind(1), pairs):
            if len(src):
                out.index_add_(0, dst, h.index_select(0, src) @ w.T)
        return out, pairs


class Pool(nn.Module):
    def __init__(self, kernel_size, stride, reduce):
        super().__init__()
        assert kernel_size == stride and reduce == "mean"
        self.k = stride

    def forward(self, h, coords, shape, output_shape):
        p = coords.clone()
        p[:, 1:] //= self.k
        key = np.ravel_multi_index(p.numpy().T, output_shape[:4])
        _, first, inverse, count = np.unique(
            key, return_index=True, return_inverse=True, return_counts=True
        )
        index = torch.from_numpy(inverse)
        val = h.new_zeros(len(first), h.shape[1]).index_add_(0, index, h)
        return (
            val / torch.from_numpy(count[:, None]),
            p[first],
            output_shape,
            types.SimpleNamespace(T=index),
        )


class Up(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        assert mode == "nearest"

    def forward(self, h, coords, shape, output_coords, output_shape, neighbor_cache):
        return h.index_select(0, neighbor_cache), output_coords, output_shape, None


def install():
    # Process-local adapter only. Does not replace installed packages on disk.
    import types

    for name in ["flex_gemm", "flex_gemm.nn", "flex_gemm.ops"]:
        if name in sys.modules:
            raise RuntimeError("Run in an isolated inference process")
        sys.modules[name] = types.ModuleType(name)
    sys.modules["flex_gemm.ops"].NeighborCache = object
    sys.modules["flex_gemm.nn"].SubmanifoldConv3d = Conv
    sys.modules["flex_gemm.nn"].SparsePool3d = Pool
    sys.modules["flex_gemm.nn"].SparseUpsample3d = Up


if __name__ == "__main__":
    torch.manual_seed(8)
    shape = (2, 7, 5, 4, 3)
    v = torch.randn(*shape)
    mask = torch.rand(*shape[:4]) > 0.4
    v[~mask] = 0
    p = mask.nonzero().int()
    conv = Conv(3, 5, 3)
    for param in conv.parameters():
        nn.init.normal_(param)
    h = v[mask]
    got, _ = conv(h, p, shape)
    expected = nn.functional.conv3d(
        v.movedim(-1, 1), conv.weight.movedim(-1, 1), conv.bias, padding=1
    )
    torch.testing.assert_close(
        got, expected.movedim(1, -1)[mask], atol=1.0e-5, rtol=1.0e-5
    )
    y, q, size, cache = Pool(2, 2, "mean")(h, p, shape, (2, 4, 3, 2, 3))
    restored = Up(2, "nearest")(y, q, size, p, shape, cache.T)[0]
    for i, point in enumerate(p):
        near = (point[0] == p[:, 0]) & ((point[1:] // 2 == p[:, 1:] // 2).all(1))
        torch.testing.assert_close(restored[i], h[near].mean(0))
    print("Sparse operations matched dense reference")
