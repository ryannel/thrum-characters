"""Neutral clay inspection views with the same orthographic camera per column."""

import ctypes
from functools import lru_cache
import subprocess

from PIL import Image
import numpy as np
from numpy.ctypeslib import ndpointer
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from .inputs import HERE, OUT
from .rig import graph, smooth

F32 = ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
I32 = ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
U8 = ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")


@lru_cache(maxsize=1)
def _load():
    lib = OUT / "clay.dylib"
    source = HERE / "clay.cpp"
    if not lib.exists() or lib.stat().st_mtime < source.stat().st_mtime:
        sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
        subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC", "-isysroot", sdk,
                        "-isystem", sdk + "/usr/include/c++/v1", str(source), "-o", str(lib)], check=True)
    draw = ctypes.CDLL(str(lib)).drawclay
    draw.argtypes = [ctypes.c_int, F32, ctypes.c_int, I32, F32, ctypes.c_int, ctypes.c_int,
                     F32, F32, F32, ctypes.c_float, U8]
    draw.restype = None
    return draw


def draw(v, tri, mask, *, size, center, span, yaw=0, pitch=0, light=-55, samples=2):
    width, height = size
    a, e, r = np.radians([yaw, pitch, light])
    eye = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    sun = np.array([np.sin(a + r), .6, np.cos(a + r)])
    pixels = np.empty((height * samples, width * samples, 3), dtype=np.uint8)

    def array(x):
        return np.ascontiguousarray(x, dtype=np.float32)

    _load()(len(v), array(v), len(tri), np.ascontiguousarray(tri, dtype=np.int32), array(mask),
            width * samples, height * samples, array(center), array(eye), array(sun), span, pixels)
    im = Image.fromarray(pixels)
    return im.resize(size, Image.Resampling.LANCZOS) if samples > 1 else im


def modesty(rig):
    # Matching slate-grey sports top and shorts material for all study images.
    # Kept separate from geometry and completely absent from any gate.
    v = rig.source.v / rig.h
    body = rig.weights[:, [i for i, n in enumerate(rig.names)
                           if "Arm" not in n and "Hand" not in n]].sum(1)
    y = v[:, 1]
    strap = smooth(.008, .076, np.abs(v[:, 0]))
    top = np.minimum(y - .623, .764 + .005 * strap - y)
    shorts = np.minimum(y - .408, .582 - y)
    a, b = (body - .44) * .16, np.maximum(top, shorts)
    signed = np.minimum(a, b) - np.maximum(0., .045 - np.abs(a - b)) ** 2 / .18
    # Diffuse the boundary by a fixed physical distance along the cage to
    # prevent the seam tracking individual influence cutoffs in the armpit.
    g = graph(rig.source)
    degree = np.diff(g.indptr)
    pin = (np.asarray(g.sum(1)).ravel() / (degree * .013 * rig.h)) ** 2
    g.data.fill(1.)
    field = spsolve(diags(pin + degree) - g, pin * signed)
    return .5 + (field + .005) * 24.
