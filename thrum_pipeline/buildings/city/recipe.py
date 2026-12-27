"""Generate an original terrace as ordinary editable JSON. No observations required."""

from pathlib import Path
import argparse
from random import Random
from .plan import plans
from ...receipts import atomic_write_json

TRADES = {
    "Produce": ("THE  GREEN  MARKET", "FRUIT  &  FLOWERS", "THE  GROCER"),
    "Draper": ("THE  CLOTH  HALL", "SILKS  &  LINENS", "THE  DRAPERY"),
    "Books": ("FOLIO  BOOKS", "BOOKS  &  PRINTS", "THE  BOOKROOM"),
    "Bakery": ("BREAD  &  BUTTER", "THE  BAKER", "RYE  &  WHEAT"),
    "General": ("GENERAL  SUPPLY", "THE  STOREHOUSE", "SOAP  &  CANDLES"),
    "Tea": ("HARBOUR  TEAS", "TEA  &  SPICE", "THE  COFFEE  HOUSE"),
}
PAINT = ("Olive", "Claret", "Marine", "Plum", "Navy", "Pine")
FINISH = ("Brick", "Cream", "Bath", "Mint", "BrownBrick", "Peach")


def recipe(seed=17, count=6, frontage=42.0, corner=True):
    """Satisfy a specified block width, arranging one split-entry shop in each group of six."""
    rng = Random(seed)
    mean = frontage / count
    if not 6.85 <= mean <= 8.4 or not 1 <= count <= 24:
        raise ValueError("This family needs 1–24 lots averaging 6.85–8.40 m")
    delta = [rng.randint(-470, 470) for _ in range(count)]
    mean_delta = sum(delta) / count
    widths = [round(mean + (n - mean_delta) / 1000, 3) for n in delta]
    widths[-1] = round(frontage - sum(widths[:-1]), 3)
    shops = list(TRADES)
    paint = list(PAINT)
    finish = list(FINISH)
    lots = []
    style = []
    for i in range(count):
        j = i % 6
        if not j:
            rng.shuffle(shops)
            rng.shuffle(paint)
            rng.shuffle(finish)
            k = min(i + 6, count)
            hero = i + min(k - i - 1, 2)
            books = shops.index("Books")
            shops[hero - i], shops[books] = shops[books], shops[hero - i]
            if widths[hero] < 7.05:
                m = max(range(i, k), key=widths.__getitem__)
                widths[hero], widths[m] = widths[m], widths[hero]
        w = widths[i]
        n = 2 + rng.randrange(2)
        depth = round(rng.uniform(11.65, 13.2), 2)
        tall = rng.choice((2, 3))
        start = round(rng.uniform(4.81, 5.017), 3)
        spacing = round(rng.uniform(2.84, 3.239), 3)
        window = round(rng.uniform(0.867, 1.148), 3)
        rows = []
        for level in range(tall):
            z = round(start + spacing * level, 3)
            h = round(min(spacing - 1.28, 1.8) - level * 0.104, 3)
            rows.append(
                [
                    [round(w * (k + 0.62) / (n + 0.24), 3), z, window, h]
                    for k in range(n)
                ]
            )
        trade = shops[j]
        lots.append(dict(id=f"M{i + 1:02}", width=w, floors=rows))
        style.append(
            dict(
                shop=trade,
                label=rng.choice(TRADES[trade]),
                paint=paint[j],
                finish=finish[j],
                depth=depth,
                wing=round(rng.uniform(3.82, 4.73), 2),
                dormers=rng.choice((0, 0, 1, 2)),
                corner=corner and i == count - 1 and trade != "Books",
            )
        )
    layout = dict(seed=seed, length=frontage, lots=lots)
    palette = dict(lots=style)
    plans(layout, palette)
    return layout, palette


def save(directory, **kwargs):
    layout, palette = recipe(**kwargs)
    atomic_write_json(directory / "layout.json", layout)
    atomic_write_json(directory / "style.json", palette)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--frontage", type=float, default=42.0)
    save(**vars(p.parse_args()))
