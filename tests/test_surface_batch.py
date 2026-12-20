"""An unseen subject uses the same solver and the same comparison rules."""

import unittest
from argparse import Namespace
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from tests.test_surface_finish import ROOT
import heads
from cast_review import verify, compare_meta, LOOK, METRICS, view_report
from finish import recipe_and_key
from assessment import read

HERE = ROOT / "proof/80-surface"


class TestBatchRecipe(unittest.TestCase):
    def plan(self, people, history=False):
        args = Namespace(
            recipe=HERE / "experiments/v96.json",
            people=people,
            parent=None,
            tag=None,
            out=None,
            show=False,
            history=history,
            seed=137,
            review=None,
        )
        with patch.object(heads, "signature", return_value="version"):
            return heads.plan(args)

    def test_one_recipe_for_unseen_people_and_for_history(self):
        names = ["case001", "newsubject"]
        cmd, folders, _ = self.plan(names)
        history, other, _ = self.plan(names[::-1], True)
        _, single, _ = self.plan(names[1:])
        self.assertEqual(folders, other)
        self.assertEqual(folders[names[1]], single[names[1]])
        for sequence in (cmd, history):
            tools = [Path(command[2]).stem for command in sequence]
            for tool in (
                "finish",
                "cast_review",
                "turn_compare",
                "feature_checks",
                "surface_support",
            ):
                self.assertEqual(tools.count(tool), 1)
                entry = sequence[tools.index(tool)]
                self.assertTrue(all(k in entry for k in names))
            self.assertLess(tools.index("finish"), tools.index("turn_compare"))
            self.assertLess(tools.index("turn_compare"), tools.index("cast_review"))
        self.assertIn("contributions", [Path(item[2]).stem for item in history])

    def test_changing_a_tracking_rule_requires_new_key(self):
        build = read(HERE / "recipe.json")
        stamp = dict(recipe=build, recipeSource="version")
        original = read(HERE / "experiments/v96.json")
        spec = deepcopy(original)
        _, source, key = recipe_and_key(stamp, spec)
        self.assertEqual(spec, original)
        operator = next(
            params for method, params in spec["passes"] if method == "field"
        )
        operator["association"]["options"]["reach"] *= 0.8
        _, again, changed = recipe_and_key(stamp, spec)
        self.assertEqual(source, again)
        self.assertNotEqual(key, changed)
        from material_sculpt import support_count

        self.assertEqual(support_count(build["steps"], spec), 19)
        with self.assertRaises(ValueError):
            support_count(build["steps"], dict(spec, support=18))


class TestBatchReport(unittest.TestCase):
    def setUp(self):
        self.facts = dict(export="fixed", stage=10, solver="shared", calibration="cal")
        self.report = dict(
            self.facts, person="test", sheet="one", glb="digest", views=dict(LOOK)
        )
        self.meta = dict(
            sheet="one",
            portrait="jpg",
            review="ok",
            comparison="test",
            limits="tol",
            views=dict(LOOK),
            surfaces=[dict(self.facts, glb={"sha256": "digest"}, used=list(LOOK))],
        )
        self.rows = {}
        for name in LOOK:
            entry = dict(
                person="test",
                export="fixed",
                hit=30,
                missing=0,
                domain=30,
                coverage=1.0,
                spill=0,
            )
            for field in METRICS:
                for key, value in dict(
                    valid=24,
                    covered=24,
                    agreeing=24,
                    missing=0,
                    within=1.0,
                    tolerance=1.0,
                ).items():
                    entry[field + "_" + key] = value
            self.rows[name] = entry

    def test_missed_neighbour_cannot_improve_the_result(self):
        failed = deepcopy(self.rows)
        row = failed["left"]
        row.update(fine_covered=23, fine_missing=1, fine_agreeing=23)
        with self.assertRaisesRegex(ValueError, "denominator"):
            verify(self.meta, self.report, failed)
        row["fine_within"] = 23 / 24
        verify(self.meta, self.report, failed)
        table = view_report(self.rows, failed)
        self.assertEqual(sum("No |" in r for r in table), 1)
        self.assertTrue(any("95.83" in r and "Left |" in r for r in table))

    def test_cannot_compare_against_a_different_reference_mesh_or_subset(self):
        for key in ["sheet", "limits", "portrait", "review", "comparison", "views"]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare_meta(self.meta, dict(self.meta, **{key: "other"}))
        for key in ["sheet", "solver", "stage", "calibration", "glb", "export"]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(self.meta, dict(self.report, **{key: "other"}), self.rows)
        del self.rows["below"]
        with self.assertRaisesRegex(ValueError, "camera"):
            verify(self.meta, self.report, self.rows)
