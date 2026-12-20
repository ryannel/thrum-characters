"""Build the skin-only map input from one colour-approved original."""

import argparse
from pathlib import Path
from atlas import location, reference, recipe, read, sha, ROOT
from turnaround import admit, skin_atlas
from skin_review import inspect


def clean(name, seed, review):
    original = location(name, seed, "bare") / "colour"
    destination = location(name, seed, "clean") / "colour"
    portrait = ROOT / "sources" / name / "front.png"
    with recipe(seed, "bare"):
        admit.approved(original, reference(portrait, original), review)
    destination.mkdir(parents=True, exist_ok=True)
    generated = destination / "generated"
    if not generated.exists():
        generated.symlink_to(
            Path("../../") / original.parent.name / "colour", target_is_directory=True
        )
    if not generated.samefile(original):
        raise ValueError("Different source")
    if (original / "illumination.png").exists():
        for key in ("illumination.png", "illumination.json"):
            link = destination / key
            if not link.exists():
                link.symlink_to(Path("generated") / key)
            if not link.samefile(original / key):
                raise ValueError("Exposure receipt changed")
    ref = reference(portrait, destination)
    with recipe(seed, "clean"):
        result = skin_atlas.prepare(destination, ref, review)
        print("Derived sheet from", sha(result), flush=True)
        if not (destination / "review.json").exists():
            admit.review(destination, ref, read(portrait.parent / "recipe.json"))
        record = inspect(destination)
        admit.approved(destination, ref, record["review"])
        print("Inspect the sheet and original-resolution details before maps.", record["review"])
        return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name")
    cli.add_argument("seed", type=int)
    cli.add_argument("review")
    args = cli.parse_args()
    clean(args.name, args.seed, args.review)
