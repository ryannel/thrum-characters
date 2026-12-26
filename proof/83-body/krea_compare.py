"""Verify private Comfy samples and make registered comparisons offline."""

import json
import sys
from PIL import Image
from krea_review import (
    HOME,
    TARGET,
    verify,
    publish,
    distance,
    report,
    bank,
    exposure,
    neck_shade,
)


def measure(names):
    target = report(TARGET, True)
    result = {}
    for name in names:
        path = HOME / (name + ".png")
        row = verify(name)
        head = not name.startswith(("rig", "plate", "body"))
        row.update(report(path, head))
        f = row["face"]
        if f:
            row["distance"] = distance(target["face"], f)
            x, y = f["eyes"]
            d = f["pupil"]
            pic = Image.open(path)

            eyes = list(map(round, [x, y, d]))
            if d >= 32 and min(x, y, pic.width - x, pic.height - y) > d:
                row["light"] = exposure(pic, eyes)
                row["sideStops"] = row["light"]["side"]
                if y + 2.55 * d < pic.height:
                    row["neck"] = neck_shade(pic, eyes)
        row["key"] = publish(name, {"Front": name}, {name: row})
        result[name] = row
        print(
            name,
            row["size"],
            f and f["pupil"],
            row.get("distance"),
            row.get("sideStops"),
            row.get("neck", {}).get("stop"),
            row["key"][:8],
        )
    return result


if __name__ == "__main__":
    path = HOME / "portrait-results.json"
    old = json.loads(path.read_bytes()) if path.exists() else {}
    old.update(measure(sys.argv[1:]))
    path.write_bytes(bank.encode(old))
