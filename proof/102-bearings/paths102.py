"""Sample a succession of cached, measured correspondences. No registration changes."""

import numpy as np
from correspond import BASE, PAIRS, EXTRA, sources, read, valid, checksum
from matcher102 import ASSETS
from inspection.dense_match import Field, tracks, pixels
from dataclasses import dataclass

SIZE = np.array([2048, 2560])


@dataclass(frozen=True)
class Transfer:
    p: np.ndarray
    q: np.ndarray
    reliability: np.ndarray
    cycle: np.ndarray
    keep: np.ndarray


class Photos:
    def __init__(self, tag, name, extra=False):
        self.home = BASE / valid(tag)
        self.name = valid(name)
        self.sources = sources(self.name, extra=extra)
        self.inputs = {k: checksum(p) for k, p in self.sources.items()}
        self.pairs = (*PAIRS, *EXTRA) if extra else PAIRS
        self.fingerprints = {}
        self.sample = None
        self._fields = {}

    def pair(self, a, b):
        if (a, b) in self._fields:
            return self._fields[a, b]
        if (b, a) in self.pairs:
            z, y = self.pair(b, a)
            return y, z
        if (a, b) not in self.pairs:
            raise ValueError("No matching study pair")
        p = self.home / ("_".join((self.name, a, b)) + ".npz")
        info = read(p.with_suffix(".json"))
        row = info["inputs"]
        spec = (info["env"]["setting"], row["stride"], row.get("reflect", False))
        if self.sample is None:
            self.sample = spec
        if (
            self.sample != spec
            or row["set"] != self.name
            or (row["a"], row["b"]) != (a, b)
            or info["env"]["models"] != ASSETS
            or not info["env"]["bidirectional"]
            or info["sha"] != checksum(p)
            or info["env"]["setting"] != row["setting"]
            or self.inputs[a] != row["first"]
            or self.inputs[b] != row["second"]
        ):
            raise ValueError("Check match receipt")
        self.fingerprints[a + "_" + b] = checksum(p.with_suffix(".json"))
        with np.load(p) as data:
            u, v = Field.load(data, "AB"), Field.load(data, "BA")
            if u.step != spec[1] or u.shape != v.shape:
                raise ValueError("Check field size")
            self._fields[a, b] = (u, v)
            return self._fields[a, b]

    def track(self, a, b):
        return tracks(*self.pair(a, b), SIZE, SIZE)

    def transfer(self, chain, p, *, confidence=0.5, tolerance=3.0):
        if not 0 <= confidence <= 1 or not 0 < tolerance < 100:
            raise ValueError("Check transfer thresholds")
        if len(set(chain)) != len(chain) or len(chain) < 2:
            raise ValueError("Invalid path")
        xy = (p + 0.5) * 2 / SIZE - 1.0
        quality = np.ones(len(xy))
        cycle = np.zeros(len(xy))
        for a, b in zip(chain, chain[1:]):
            direct, reverse = self.pair(a, b)
            pred, score = direct.at(xy)
            back, t = reverse.at(pred)
            quality = np.minimum(quality, np.minimum(t, score))
            err = np.linalg.norm(0.5 * (xy - back) * SIZE, axis=1)
            cycle = np.maximum(cycle, err)
            xy = pred
        valid = (quality >= confidence) & (cycle <= tolerance)
        return Transfer(p, pixels(xy, SIZE), quality, cycle, valid)
