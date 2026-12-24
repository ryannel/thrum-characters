import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.cohort import assessment
from inspection.records import Record


def sample(
    actor,
    stage,
    views=("front", "turn"),
    *,
    rule="r1",
    unit="deg",
    split="development",
    reject=None
):
    r = Record(actor, stage, "v1", split, "sculpt", rule)
    for view in views:
        c = r.case("smile", view, [actor, view], fitted=view == "front")
        if reject == view:
            r.cases[c]["rejected"] = "weak pose"
            r.add(c, "registration", "camera", "rejected", "mm", coverage=0.0)
            continue
        r.add(
            c,
            "brow",
            "change",
            "missing" if stage == "later" else "close",
            unit,
            error=3.0 if stage == "later" else 1.0,
            tolerance=0.3,
        )
    return r.result()


def pair(key, **options):
    return key, sample(key, "initial", **options), sample(key, "later", **options)


class CohortTests(unittest.TestCase):
    def test_each_actor_retains_their_own_split_and_gaps(self):
        result = assessment(
            [pair("first"), pair("held", reject="turn", split="holdout")]
        )
        cells = result["rows"]["smile/turn/brow/change"]["cells"]
        self.assertTrue(result["regression"])
        self.assertEqual(cells["held"]["rejection"], "weak pose")
        self.assertIsNone(cells["held"]["new"])
        self.assertEqual(cells["held"]["change"], "unmeasured")
        self.assertEqual(cells["first"]["change"], "regressed")
        self.assertEqual(result["actors"]["held"]["split"], "holdout")
        self.assertEqual([x["actor"] for x in result["repeated"]], ["first"])
        self.assertEqual(result["repeated"][0]["views"][1]["role"], "excluded")

    def test_missing_case_is_regression_even_with_one_actor(self):
        result = assessment(
            [("u", sample("u", "initial"), sample("u", "initial", views=["front"]))]
        )
        self.assertTrue(result["regression"])
        self.assertEqual(
            result["rows"]["smile/turn/brow/change"]["cells"]["u"]["change"], "lost"
        )

    def test_bad_units_rules_and_duplicates(self):
        for other in [pair("same"), pair("y", rule="r2"), pair("z", unit="mm")]:
            with self.assertRaises(ValueError):
                assessment([pair("same"), other])
        with self.assertRaises(ValueError):
            assessment([])
