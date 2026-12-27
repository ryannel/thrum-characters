"""Two original 42 m row libraries for the quarter transfer study.

Produce ordinary frontages files so an agent can take ownership of one recipe.
The two streets have different widths per shop and different planning rules.
"""

from pathlib import Path
import argparse
from .recipe import recipe
from .neighbourhood import curate, SUFFIXES
from .plan import plans
from ...receipts import atomic_write_json

TRADERS = (
    "ASH ROWAN FINCH LARCH KITE PORTER RIVERS MARSH BURNS DALE WREN "
    "COPPER LOCKE LARK PARKER LINDEN SMITH ARCHER SWIFT BROOKS "
    "FENN PIER KNIGHT PIPER FIELD GLASS STONE"
).split()


def author(directory):
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("Keep existing inputs. Choose an empty recipe folder.")
    labels = set()
    for zone, pairs, count, start in [("quay", 7, 6, 0), ("gardens", 6, 5, 14)]:
        blocks = []
        for j in range(pairs):
            item = dict(length=42)
            for k, side in enumerate(("north", "south")):
                index = 2 * j + k + start
                source = f"R{index + 1:02}"
                survey, style = recipe(seed=927 + index, count=count)
                curate(survey, style, index % 24, 291 + index)
                for i, lot in enumerate(style["lots"]):
                    owner = TRADERS[
                        (index + list(SUFFIXES).index(lot["shop"]) * 4) % len(TRADERS)
                    ]
                    lot["label"] = owner + "  " + lot["label"].split("  ", 1)[1]
                    if lot["label"] in labels:
                        raise ValueError("Check sign diversity")
                    labels.add(lot["label"])
                    if zone == "quay":
                        lot["finish"] = (
                            "Brick",
                            "BrownBrick",
                            "Brick",
                            "Bath",
                            "Cream",
                            "Brick",
                        )[(i + index) % 6]
                        lot["dormers"] = (0, 0, 1, 0)[(index + i) % 4]
                    else:
                        lot["finish"] = ("Bath", "Cream", "Bath", "Peach", "Mint")[
                            (i + j) % 5
                        ]
                        lot["dormers"] = (2, 1, 2, 2, 0)[i]
                plans(survey, style)
                item[side] = dict(
                    layout=f"{source}/layout.json", style=f"{source}/style.json"
                )
                atomic_write_json(directory / source / "layout.json", survey)
                atomic_write_json(directory / source / "style.json", style)
            blocks.append(item)
        atomic_write_json(directory / (zone + ".json"), dict(blocks=blocks))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    author(**vars(p.parse_args()))
