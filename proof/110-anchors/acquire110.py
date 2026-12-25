"""Paired frontal tests. Offline plan only, no acquisition or remote calls."""

from dataclasses import dataclass
import argparse
from cache100 import verify, pin, read
from vowels102 import Trial
from edit import h3

CASES = (("nessa", "aa"), ("nessa", "ee"), ("fixturea", "aa"), ("fixtureb", "aa"))
LABELS = ("prior", "seen", "fixed", "neutral")
MOTION = {
    "aa": "The jaw rotates down. The relaxed lips part widely into a round vertical opening. A generous dark space separates the upper and lower teeth, with the tongue low behind the lower incisors.",
    "ee": "The corners spread sideways. Both upper and lower incisors show. A thin dark space separates the rows.",
}


@dataclass(frozen=True)
class Case:
    actor: str
    action: str
    view: str = "front"

    @property
    def key(self):
        return "_".join((self.actor, self.action, self.view))

    def source(self, state):
        if self.actor == "nessa":
            if self.view == "front":
                return dict(anchor="clear", smile="actsmile", aa="actaa", ee="faceee")[
                    state
                ]
            return (
                "c" + self.view
                if state == "anchor"
                else "arc" + state + "_" + self.view
            )
        return "_".join((self.actor, state, self.view))

    def name(self, variant):
        if variant in ("anchor", "smile"):
            return self.source(variant)
        if variant in ("info", "still"):
            return variant + "_" + self.source(self.action)
        if variant == "prior":
            return self.source(self.action)
        return "axis_" + variant + "_" + self.key


def plan(case):
    if (case.actor, case.action) not in CASES or case.view != "front":
        raise ValueError("Check development capture")
    prior = case.name("prior")
    smile = case.name("smile")
    anchor = case.name("anchor")
    g = read(pin(prior))
    size = tuple(verify(prior)["size"])
    seed = g["noise"]["inputs"]["noise_seed"]
    text = g["condition"]["inputs"]["prompt"]
    if g != h3(text, (anchor,), size, seed) or any(
        tuple(verify(k)["size"]) != size for k in (smile, anchor)
    ):
        raise ValueError("Check original exposure")
    yield Trial(case.name("seen"), (smile,), text, size, seed)
    change = (
        " Release the smile completely. The cheeks settle down, eyes open naturally and sides of the mouth relax. "
        + MOTION[case.action]
        + " The upper jaw stays fixed to the skull. Preserve the individual upper teeth exactly in place, the same size, spacing and shape. The lips slide over them as the lower jaw moves. "
    )
    yield Trial(case.name("fixed"), (smile,), text + change, size, seed)
    own = (
        " Use <Picture 2> only as a dental reference photographed from the same camera. Its upper incisors are fixed to the skull, including the location of their bottom edges. "
        "Keep the relaxed cheeks and eyes of <Picture 1>. " + MOTION[case.action]
    )
    yield Trial(case.name("neutral"), (anchor, smile), text + own, size, seed)


def batch():
    return [t for args in CASES for t in plan(Case(*args))]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", action="store_true")
    args = cli.parse_args()
    for trial in batch():
        if args.stage:
            trial.stage()
        print(trial.label, trial.size, trial.seed, trial.sources)
