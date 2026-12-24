"""Cross-check selected MPS transfers on CPU. Deliberately slow. Local only."""

import argparse
from time import monotonic
from unittest.mock import patch
from PIL import Image
import torch
import numpy as np
from correspond import CONFIG, BASE, load, runpair, pack, checksum, write, valid
from inspection.dense_match import tracks, Field
from paths102 import Photos


ORIGINAL = {
    "calm2_front_left45": "51e5d30b4cc37a7fb8a429d759a51a9f131a4e75eb0f391ebec9a6623a380255",
    "calm2_front_low": "c5ff9bac86e604a090399b5addcb30c7209752338a385c65fea84a79799020b4",
    "neutral_front_left45": "66191609638e490c5707a03d02113718e97c90c36b2a04366f5a36fdefba6913",
    "neutral_front_low": "dd096405b60d6c1b769f75625a821c480f8a3d1aa6f3f6c9e39859b11596b28d",
}


def run(tag, cache="field1", repeat=False):
    out = BASE / valid(tag)
    out.mkdir()
    torch.set_num_threads(5)
    results = {}
    with patch.object(torch.backends.mps, "is_available", lambda: False):
        model, env = (
            load(CONFIG, "base") if repeat else (None, dict(device="cpu", replay=True))
        )
        if env["device"] != "cpu":
            raise ValueError("Check fallback")
        for name in ("calm2", "neutral"):
            s = Photos(cache, name, True)
            for a, b in (("front", "left45"), ("front", "low")):
                key = "_".join((name, a, b))
                path = out / (key + ".npz")
                start = monotonic()
                if repeat:
                    with Image.open(s.sources[a]) as x, Image.open(s.sources[b]) as y:
                        saved = pack(
                            runpair(model, x.convert("RGB"), y.convert("RGB")), 2
                        )
                        with path.open("xb") as f:
                            np.savez(f, **saved)
                else:
                    path = BASE / ".test" / ("cpu_" + key + ".npz")
                    if checksum(path) != ORIGINAL[key] or cache != "field1":
                        raise ValueError("Check original or use --repeat")
                with np.load(path) as d:
                    xy = [Field.load(d, j) for j in ("AB", "BA")]
                pred = tracks(*xy, [2048, 2560], [2048, 2560])
                mps = s.track(a, b)
                result = dict(
                    cpu=int(pred.keep().sum()),
                    mps=int(mps.keep().sum()),
                    mean=float(np.abs(mps.confidence - pred.confidence).mean()),
                    seconds=monotonic() - start,
                    source=[checksum(s.sources[k]) for k in (a, b)],
                    output=checksum(path),
                )
                results[key] = result
                write(out / (key + ".json"), result)
                print(key, result["cpu"], result["mps"], result["mean"])
    write(out / "repeat.json", dict(environment=env, results=results))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--cache", default="field1")
    cli.add_argument("--repeat", action="store_true", help="Recompute all four fields")
    run(**vars(cli.parse_args()))
