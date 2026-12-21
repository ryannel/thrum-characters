"""Provider-free capture planning, source binding and isolation."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parents[1]/"proof/83-body"
with patch.object(sys,"path",[str(HERE),*sys.path]):
    import h3_orbit as orbit
    import h3_session
    import h3_turn
    from h3_brief import Appearance, brief


class Cameras(unittest.TestCase):
    def setUp(self):
        self.cast=json.loads((HERE/"orla-orbit.json").read_bytes())

    def test_selected_originals_and_worker_match_the_planning_view(self):
        with patch.object(sys,"path",[str(HERE),*sys.path]):
            for name in orbit.ORDER:
                if name in ("front","rear"):
                    continue
                job="capture48_clean_"+name
                row=orbit.plan(dict(self.cast,selection={name:job}))[orbit.ORDER.index(name)]
                self.assertEqual(row["spec"],json.loads(json.dumps(h3_turn.prescribed(job))))
        with self.assertRaises(ValueError):
            orbit.plan(self.cast,{})
        with self.assertRaises(ValueError):
            orbit.plan(dict(self.cast,order=['front']*10))
        with self.assertRaises(ValueError):
            brief("unknown")

    def test_fresh_subject_is_independent_of_orla(self):
        new=dict(id="example",heightMetres=1.86,front=dict(job="examplefront",sha256="b"*64),
                 appearance=dict(pronoun="his",subject="person",markings="complexion",coverage="lower"))
        photos=orbit.plan(new)
        self.assertEqual(sum(r["reuse"] for r in photos),1)
        for r in photos[1:]:
            self.assertEqual(r["inputs"],{"examplefront.png":"b"*64})
            text=r["spec"]["prompt"]
            self.assertNotRegex(text,r"\bher\b|areola|nipple|Orla|freckles")
            self.assertEqual(text.count("cobalt"),1)
        with self.assertRaises(ValueError):
            Appearance(pronoun="invalid")

    def test_guide_is_bound_to_view_and_graph(self):
        key="shot_orla_high_guide"
        row=orbit.attempt(self.cast,key)
        self.assertEqual(row["view"],"high")
        self.assertEqual(row["spec"]["guides"],["blend48.png",key+"_rays.png"])
        receipt=dict(variant=key,study=row["spec"],inputs=row["inputs"],size=list(orbit.SIZE),seed=orbit.EDIT_SEED)
        orbit.check_receipt(row,receipt)
        for wrong in (dict(inputs={}),dict(seed=42),dict(variant="shot_other_high_guide"),
                      dict(study=dict(row["spec"],guides=list(reversed(row["spec"]["guides"]))))):
            with self.assertRaises(ValueError):
                orbit.check_receipt(row,dict(receipt,**wrong))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in row["inputs"]:
                (root/name).write_bytes(name.encode())
            with self.assertRaises(ValueError):
                orbit.worker(row,root)
            files={name:orbit.digest(root/name) for name in row["inputs"]}
            self.assertEqual(orbit.worker(dict(row,inputs=files),root),row["spec"])

    def test_ineligible_transfers_are_blocked_before_connecting(self):
        with patch.object(h3_session,"ROOT",h3_session.ORBIT),patch.object(h3_session,"verify") as verify:
            for action,items in (("upload",[]),("form",[]),("submit",["shot_someone_left"]),
                                 ("geometry",["portrait48"]),("collect",["../file"])):
                with self.assertRaises(ValueError):
                    h3_session.connect(action,items)
            verify.assert_not_called()
            start=datetime.now(timezone.utc)
            limit=h3_session.remaining_deadline(start,.59)
            self.assertLessEqual(limit-start,timedelta(hours=7/.615))
            self.assertEqual(h3_session.lease(start,start),start+timedelta(hours=2))
