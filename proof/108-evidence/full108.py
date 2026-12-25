"""Evaluate the inspection desk's area, contour, visibility and identity checks in the fit loop."""

from pathlib import Path
import argparse
from functools import partial
import numpy as np
from screens108 import valid, read, digest
from mouth import CACHE, GROUPS
from inspection.records import Record, compare, contract
from inspection.visibility import Evidence, measure, add
from inspection import layers
from evidence107 import evidence
from local108 import STEP
from select108 import rendered, search
from raster import raster

RULES = Path(__file__).resolve().parents[2] / "pipeline/inspection"
KINDS = dict(enamel=(5, 6), upper_teeth=(5,), lower_teeth=(6,), tongue=(7,))


def report(ledger, m, v, a, p, image):
    # Source scores are rounded to the precision recorded by the desk.
    # Prove we reproduce its original operating point before trusting a revision.
    book = Record(
        ledger["actor"],
        "preview",
        ledger["asset"],
        ledger["split"],
        "material",
        ledger["rules"],
    )
    case = book.case(a, v.name, ledger["cases"][a + "/" + v.name]["inputs"])
    reference = ledger["rows"]
    projected = v.frame.project(p)
    ids = image["labels"]
    for name, codes in GROUPS.items():
        key = case + "/" + name + "/"
        meta = reference[key + "overlap"]
        info = meta["details"]
        supp = Evidence(
            v.z[name + "_likely"],
            v.z[name + "_core"],
            v.z[name + "_possible"],
            info["split_dice"],
        )
        visible = np.isin(ids, codes)
        pad = info.get("margin_mm", 0.4)
        scores = measure(supp, visible, STEP, uncertainty=pad)
        veto = info.get("source_conflict", False)
        if veto:
            scores.update(status="weak", error=None)
        add(book, case, name, scores)
        if name in KINDS:
            foot = (
                raster(
                    projected, m.t[np.isin(m.m["part"], KINDS[name])], *v.frame.shape
                )[0]
                >= 0
            )
            limit = reference[key + "blocked"]["details"]["margin"]
            field = layers.partition(supp, visible, foot, image["part"], STEP, limit)
            layers.record(book, case, name, field, supp, veto=veto)
    if a == "smile":
        count = evidence(m.f.images[v.name]).compare(image["teeth"])
        usable = count["labelled"] > 0 and not reference[case + "/enamel/overlap"][
            "details"
        ].get("source_conflict")
        book.add(
            case,
            "upper_teeth",
            "number",
            "inspect" if usable else "weak",
            "fraction",
            error=count["wrong"] / count["labelled"] if usable else None,
            tolerance=0.02,
        )
    paper = book.result()
    saved = dict(paper, rows={k: reference[k] for k in paper["rows"]})
    return compare(saved, paper)


class Inspector:
    def __init__(self, m, doc, prior="profileprev1", fraction=1.0):
        if not 0 < fraction <= 1:
            raise ValueError("Check error reserve")
        self.fraction = fraction
        self.m = m
        file = CACHE / valid(prior) / "report.json"
        self.ledger = read(file)
        if self.ledger["asset"] != doc["sha256"] or m.s.level != 2:
            raise ValueError("Check prior master")
        self.seal = dict(
            report=prior,
            fraction=fraction,
            receipt=digest(file),
            logic=contract(
                [
                    Path(__file__),
                    *[RULES / (n + ".py") for n in ["records", "layers", "visibility"]],
                ]
            ),
        )

    def start(self, a, pos, baseline):
        self.a = a
        for k, v in self.m.views[a].items():
            test = report(self.ledger, self.m, v, a, pos, baseline[k])
            changed = {
                key: t
                for key, t in test["rows"].items()
                if t["change"] not in ("stable", "unmeasured")
            }
            if changed:
                raise ValueError(("Approximation moves a protected reading", changed))

    def reject(self, p, slot):
        denied = []
        for k, v in self.m.views[self.a].items():
            screen = rendered(self.m, p, v, slot)
            test = report(self.ledger, self.m, v, self.a, p, screen)
            for key, t in test["rows"].items():
                drift = t.get("delta")
                limit = self.ledger["rows"][key]["tolerance"]
                spent = drift is not None and drift > self.fraction * limit
                if spent or t["change"] in ("lost", "regressed"):
                    denied.append((k, "/".join(key.split("/")[2:])))
        return denied


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("studies", nargs="+")
    cli.add_argument("--tolerance", type=float, default=0.008)
    cli.add_argument("--fraction", type=float, default=1.0)
    args = vars(cli.parse_args())
    review = partial(Inspector, fraction=args.pop("fraction"))
    search(**args, review=review)
