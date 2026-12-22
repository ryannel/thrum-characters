"""Registration checks shared by the offline rear packet and the front controller."""
import json
import math
import numpy as np
import h3

PACKAGES = ("numpy==2.5.5", "pillow==13.0.0", "requests==2.34.2", "safetensors==0.8.0",
            "scipy==1.18.1", "torch==2.16.0", "torchvision==0.29.2", "transformers==5.27.1")
REGIONS = {"full": dict(box=[0, 0, 5632, 8448], input=[1364, 2046], size=[682, 1023]),
           "_crop": dict(box=[1295, 1140, 4337, 5196], input=[1152, 1536], size=[768, 1024])}


def verify_return(receipt, folder, grids=REGIONS):
    """Validate registration before a separate, explicit review and pinning step."""
    meta = json.loads((folder / "fields.json").read_bytes())
    path = folder / "fields.npz"
    if (meta["image"] != receipt["sha256"] or meta["models"] != receipt["extensions"]
            or meta["view"] != receipt["study"]["view"] or meta["regions"] != grids
            or set(meta["seconds"]) != {"pose", "normal", "pointmap"}
            or any(not math.isfinite(t) or t < 0 for t in meta["seconds"].values())
            or meta["sha256"] != h3.digest(path)):
        raise ValueError("Wrong photograph, predictors, grids or field receipt")
    expected = {"pose": (63, 3)}
    regions = dict(grids)
    if receipt["study"]["view"] == "front":
        regions["_control"] = grids["_crop"]
    for key, region in regions.items():
        suffix = "" if key == "full" else key
        for task in ("normal", "pointmap"):
            expected[task + suffix] = (*region["size"][::-1], 3)
    with np.load(path, allow_pickle=False) as arrays:
        if sorted(arrays.files) != sorted(expected):
            raise ValueError("Missing or unexpected observation")
        for key, shape in expected.items():
            a = arrays[key]
            if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError("Invalid prediction " + key)
    return meta["sha256"]
