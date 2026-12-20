"""A matched-seed colour trial. Never replaces an existing capture or requests maps."""
import argparse
import atlas
from study import key

# Keep the separate template and output namespace outside the running solver.
TEMPLATE = "open"
if TEMPLATE not in atlas.VARIANTS:
    atlas.VARIANTS = (*atlas.VARIANTS, TEMPLATE)


def trial(name, seed, portrait, paid):
    origin = atlas.location(name, seed, "bare") / "colour"
    original = atlas.read(origin / "sheet-submission.json")
    target = atlas.location(name, seed, TEMPLATE) / "colour"
    ref = atlas.ROOT / "sources" / name / "front.png"
    if not (origin / "illumination.png").exists() or atlas.sha(ref) != portrait:
        raise ValueError("This trial needs the existing exposure-controlled portrait")
    prepared = atlas.conditioning.conditioned(ref, target, create=True)
    if {prepared.name: atlas.sha(prepared)} != original["inputs"]:
        raise ValueError("Conditioning differs from the original generation")
    with atlas.recipe(seed, TEMPLATE):
        if original["config"] != atlas.capture.CONFIG:
            raise ValueError("Generation settings differ")
    atlas.colour(name, seed, portrait, paid=paid, correct=True, variant=TEMPLATE)
    if (target / "review.json").exists():
        from skin_review import inspect
        info = inspect(target)
        print("Review", info["review"], "blocked", info["blockers"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", type=key)
    cli.add_argument("seed", type=int)
    cli.add_argument("portrait")
    cli.add_argument("--paid", action="store_true")
    args = cli.parse_args()
    trial(args.name, args.seed, args.portrait, args.paid)

