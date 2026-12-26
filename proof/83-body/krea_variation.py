"""Compare A to the same smile without an explicit dimple and slightly lighter irises."""

from copy import deepcopy
import sys
from krea_smile import ROOT as SMILE, HERE, account as prior
from krea_tint import read, digest, stage
from krea_tint_run import cost, execute

ROOT = SMILE.parent / "variation"
PRIOR = "daeeba414e4d1ebbecf6f7d8b788efd843d0c197062e7f2b558a7c814fc9f669"
GROUPS = ("cheek",)
LIMIT = 13
ORIGINAL = "crisp clear emerald-green irises with fine radial fibres"
EYES = (
    "crisp bright emerald-green irises with fine radial fibres",
    "crisp clear light emerald-green irises with fine radial fibres",
    "crisp clear emerald-green irises with fine radial fibres catching the light",
    "crisp clear emerald-green irises lit softly by the window, with fine radial fibres",
    "crisp clear emerald-green irises with fine radial fibres and small white catchlights",
    "crisp clear pale emerald-green irises with fine radial fibres",
    "crisp clear emerald-green irises with bright green radial fibres",
    "crisp clear emerald-green irises with fine radial fibres and a soft reflection of a window",
)


def account(closed=False):
    return cost(ROOT, SMILE, prior(closed=True)["estimatedUSD"], 4.85, closed)


def parent():
    name = "firstbold5"
    pin = HERE / "krea-smile.json"
    receipts = SMILE / "receipts.json"
    graph = SMILE / (name + ".json")
    if (
        digest(pin) != PRIOR
        or digest(receipts) != read(pin)["receipts"]
        or digest(graph) != read(receipts)[name]["graph"]
        or digest(graph.with_suffix(".png")) != read(pin)["photographs"][name]
    ):
        raise ValueError("Check prior text-only sample")
    return read(graph)


def vary(original, words):
    g = deepcopy(original)
    final = g["positive"]["inputs"]
    if final["text"].count(ORIGINAL) != 1 or words.count("emerald") != 1:
        raise ValueError("Check chosen eyes")
    final["text"] = final["text"].replace(ORIGINAL, words)
    return g


DIMPLE = " Her left cheek dimples."


def cheek(original, words=ORIGINAL, *, phrase="", exclude=""):
    g = vary(original, words)
    last = g["positive"]["inputs"]
    if last["text"].count(DIMPLE) != 1:
        raise ValueError("Check cheek cue")
    last["text"] = last["text"].replace(DIMPLE, phrase)
    g["negative"]["inputs"]["text"] += exclude
    return g


def cases(tag):
    if tag == "cheek":
        g = parent()
        return {
            "control": g,
            "plain": cheek(g),
            "gleam": vary(g, EYES[0]),
            "soft": cheek(g, phrase=" Her cheeks are softly rounded."),
            "natural": cheek(
                g, exclude=" Deep dimples, hollow cheeks, pits in the skin."
            ),
            **{
                f"light{i:02}": cheek(g, text)
                for i, text in zip((1, 2, 3, 4, 5, 6, 9, 11), EYES, strict=True)
            },
        }
    raise ValueError("No second study planned")


def planned(write=None):
    if write and write not in GROUPS:
        raise ValueError(write)
    rows = {}
    for tag in GROUPS:
        tests = cases(tag)
        if (
            len(tests) + len(rows) > LIMIT
            or set(rows) & set(tests)
            or (tag == write and any((ROOT / (k + ".sent")).exists() for k in tests))
        ):
            raise ValueError("Check new cases")
        rows.update(stage(tag, tests, write == tag, root=ROOT))
    return rows


if __name__ == "__main__":
    action, *names = sys.argv[1:]
    if action == "plan":
        (tag,) = names
        data = planned(tag)
        print(" ".join(n for n, item in data.items() if item["group"] == tag))
    else:
        execute(
            action,
            tuple(names),
            root=ROOT,
            limit=LIMIT,
            groups=GROUPS,
            budget=account,
            check=planned,
            entry=__file__,
        )
