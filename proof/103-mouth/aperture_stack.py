"""Only the stock control and samples affected by the new expression channels."""

from closed_stack import complete
from oral_stack import run
import argparse
from articulation100 import blend


def relevant(
    names,
    recipes,
    steps=4,
    extra=True,
    *,
    actions=("smile", "aa"),
    ticks=4,
    paths=(),
    samples=50,
):
    channels = ["Detail " + k.title() for k in actions]
    if not channels or not set(channels) <= set(names):
        raise ValueError("Check corrective channels")
    if ticks % 4 or not 4 <= ticks <= 40 or not 2 <= samples <= 160:
        raise ValueError("Check path resolution")
    for key, state in complete(names, recipes, ticks, extra):
        if key in ("stock/rest", "control/jawOpen") or any(
            state.get(n) for n in channels
        ):
            yield key, state
    target = {"rest": {}, **{k: x["controls"] for k, x in recipes["actions"].items()}}
    for name in paths:
        a, b = name.split("/")
        if a == b or (a not in actions and b not in actions):
            raise ValueError("Need an affected path")
        for i in range(1, samples):
            if (i * ticks) % samples == 0:
                continue
            yield f"path/{a}-{b}/{i}/{samples}", blend(
                target[a], target[b], i / samples
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("--master", default="travel1")
    cli.add_argument("--levels", nargs="+", type=int, default=[0, 1, 2])
    cli.add_argument("--actions", nargs="+", default=["smile", "aa"])
    cli.add_argument("--ticks", type=int, default=4)
    cli.add_argument("--paths", nargs="*", default=[])
    cli.add_argument("--samples", type=int, default=50)
    cfg = cli.parse_args()

    def source(*args):
        return relevant(
            *args,
            actions=cfg.actions,
            ticks=cfg.ticks,
            paths=cfg.paths,
            samples=cfg.samples,
        )

    run(cfg.tag, cfg.master, cfg.levels, pose_source=source)
