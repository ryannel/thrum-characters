"""Re-score the archived two 4K requests on blend48. Independent of the new bank."""
import argparse
import json

import numpy as np
from PIL import Image

from h3_nano_pair_maps import measure, bank
import h3_front_nano as old
from h3_front_maps import google_maps

PIN = "1aa944a64738624c251b88109a42f2e33b72a5d8197159b8e67c67c50be6b8ff"


def historical():
    frozen = bank.read(old.HERE / "front-fields.json")["checks"]["google"]
    receipt = old.results()
    if (any(frozen[k] != value for k, value in receipt.items())
            or any(item["status"] != "received" or item["size"] != [3328, 4992]
                   for item in receipt["results"].values())):
        raise ValueError("Restore the archived two 4K requests and blend48")
    with Image.open(old.SOURCE) as image:
        rgb = np.asarray(image.convert("RGB").resize((1364, 2046), Image.Resampling.LANCZOS))
    stats, _ = measure(*google_maps(), rgb, render=False)
    return dict(receipt=receipt, stats=stats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    payload = bank.encode(historical())
    pin = bank.digest(payload)
    if args.check and pin != PIN:
        raise ValueError("Changed historical comparison")
    path = old.FOLDER.parent / "nano-pair-control" / (pin + ".json")
    bank.atomic(path, payload)
    print(path)
    print(json.dumps(json.loads(payload), indent=2))
