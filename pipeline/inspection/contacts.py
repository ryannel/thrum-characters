"""Indexed contacts on dense evaluated surfaces, with stable triangle provenance."""

from __future__ import annotations

from collections import Counter
import ctypes
from functools import lru_cache
import threading
import weakref
import numpy as np
from base import ROOT
from native_build import shared_object


@lru_cache(maxsize=1)
def _load():
    path = shared_object(
        ROOT / "pipeline/swept.cpp",
        ROOT / ".cache/libswept.so",
        ["-std=c++17", "-O3", "-shared", "-fPIC", "-pthread"],
        stdlib=True,
    )
    lib = ctypes.CDLL(str(path))
    ptr = ctypes.c_void_p
    lib.self_query_new.argtypes = [ptr, ptr, ctypes.c_int]
    lib.self_query_new.restype = ptr
    lib.self_query_delete.argtypes = [ptr]
    lib.self_query_delete.restype = None
    lib.self_query_pairs.argtypes = [ptr, ptr, ptr, ptr, ctypes.c_int]
    lib.self_query_pairs.restype = ctypes.c_int
    return lib


def points(v):
    x = np.ascontiguousarray(v, dtype=np.float64)
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or not 0 < len(x) <= 2**28
        or not np.isfinite(x).all()
    ):
        raise ValueError("Check geometry")
    return x


class Contacts:
    """Triangle pairs, independent of policy about allowed material contact.

    Skip triangles with shared indices. Test exactly one pose or a linear
    interval in millimetres. An unresolved interval counts as a possible hit.
    Rebuild for a different vertex order or tessellation.
    """

    def __init__(self, v, tri):
        x = points(v)
        t = np.asarray(tri)
        if (
            t.ndim != 2
            or t.shape[1] != 3
            or not 0 < len(t) <= 2**28
            or t.dtype.kind not in "iu"
            or t.min() < 0
            or t.max() >= len(x)
            or any(np.any(t[:, i] == t[:, i - 1]) for i in range(3))
        ):
            raise ValueError("Check triangles and indices")
        t = np.ascontiguousarray(t, dtype=np.int32)
        lib = _load()
        self.lock = threading.Lock()
        self.n = len(x)
        self.pointer = lib.self_query_new(x.ctypes.data, t.ctypes.data, len(t))
        if not self.pointer:
            raise MemoryError("Cannot build contact tree")
        self.finalize = weakref.finalize(self, lib.self_query_delete, self.pointer)
        self._query = lib.self_query_pairs

    def pairs(self, current, next_pose=None, *, max_pairs=2**20):
        if not isinstance(max_pairs, int) or not 0 < max_pairs < 2**28:
            raise ValueError("Invalid pair limit")
        a = points(current)
        b = a if next_pose is None else points(next_pose)
        if len(a) != self.n or a.shape != b.shape:
            raise ValueError("Lost material correspondence")
        cap = min(max_pairs + 1, 512)
        with self.lock:
            if not self.finalize.alive:
                raise ValueError("Closed tree")
            while True:
                out = np.empty((cap, 2), dtype=np.int32)
                n = self._query(
                    self.pointer, a.ctypes.data, b.ctypes.data, out.ctypes.data, cap
                )
                if n < cap:
                    a0 = out[:n]
                    return a0[np.lexsort((a0[:, 1], a0[:, 0]))]
                if n > max_pairs:
                    raise OverflowError("Too many contacts to report")
                cap = min(max_pairs + 1, cap * 4)

    def close(self):
        with self.lock:
            self.finalize()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


MATERIALS = ("skin", "sclera", "iris", "pupil", "teeth", "tongue", "gingiva")
GROUPS = ("skin", "globe", "globe", "globe", "teeth", "tongue", "teeth")


def classify(part, pairs):
    """Match the established master convention, retaining ignored pairs too.

    The sculpt uses one eye assembly and two nested dental components.
    Connections inside the eye and across a tooth root and gum are expected.
    Use separate fit measurements for these interfaces.
    """
    tags = np.asarray(part)
    p = np.asarray(pairs)
    if (
        tags.ndim != 1
        or tags.dtype.kind not in "iu"
        or np.any(tags >= len(MATERIALS))
        or np.any(tags < 0)
        or p.ndim != 2
        or p.shape[1] != 2
        or p.dtype.kind not in "iu"
        or np.any(p < 0)
        or np.any(p >= len(tags))
    ):
        raise ValueError("Check material identities and pair indices")
    a, b = tags[p].T
    eye = (a >= 1) & (a <= 3) & (b >= 1) & (b <= 3)
    gum = ((a == 4) & (b == 6)) | ((a == 6) & (b == 4))
    return p[~(eye | gum)], p[eye | gum]


def by_type(tags, pairs):
    return dict(
        Counter("+".join(sorted((GROUPS[i], GROUPS[j]))) for i, j in tags[pairs])
    )


def lineage(corner, counts, skin_faces, level):
    """Integer FACE attributes, never interpolated positions or nearest UV."""
    tags = np.asarray(corner)
    if (
        tags.ndim != 1
        or tags.dtype.kind not in "iu"
        or not len(tags)
        or not isinstance(level, int)
        or not 0 <= level <= 7
        or not 0 < skin_faces
        or tags.min() < 0
        or tags.max() >= skin_faces
        or not np.all(np.bincount(tags, minlength=skin_faces) == 4**level)
    ):
        raise ValueError("Incomplete quad ancestry")
    ids = np.asarray(counts)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or not len(ids)
        or ids.min() < 0
        or ids.max() >= len(tags)
        or not np.all(np.bincount(ids, minlength=len(tags)) == 2)
    ):
        raise ValueError("Expected two triangles per surface quad")
    return tags[ids]


def sites(parent, tri, part, reference, posed, pairs, regions):
    """Track *only* offending pairs. Identify both sides by coarse face ID.

    Parent IDs are local to the unreduced skin cage. Non-skin triangles
    retain a stable component name. Centroids locate triangles on the two
    surfaces. They are not contact positions or penetration depth.
    """
    if (
        len(tri) != len(part)
        or len(parent) != len(tri)
        or reference.shape != posed.shape
    ):
        raise ValueError("Mismatched geometry")
    bad, ignored = classify(part, pairs)
    if not len(bad):
        return {}, bad, len(ignored)
    found = {}
    for i, j in bad:

        def key(k):
            if part[k] == 0:
                u = int(parent[k])
                if u < 0 or u >= len(regions):
                    raise ValueError("Unknown skin patch")
                return str(regions[u]), u
            return MATERIALS[part[k]], -1

        a, b = key(i), key(j)
        if b < a:
            a, b, i, j = b, a, j, i
        name = f"{a[0]}-{a[1]}__{b[0]}-{b[1]}"
        if name not in found:
            r = tri[[i, j]]
            found[name] = dict(
                regions=[a[0], b[0]],
                parents=[a[1], b[1]],
                indices=[int(i), int(j)],
                neutral_mm=reference[r].mean(1).round(4).tolist(),
                posed_mm=posed[r].mean(1).round(4).tolist(),
                pairs=0,
            )
        found[name]["pairs"] += 1
    assert sum(r["pairs"] for r in found.values()) == len(bad)
    return found, bad, len(ignored)
