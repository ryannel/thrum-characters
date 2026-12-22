"""Contract tests for the offline shape and camera scorecard."""
import sys
import unittest
import numpy as np
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
with patch.object(sys,'path',[str(ROOT/'proof/83-body'),str(ROOT/'pipeline'),*sys.path]):
    import h3_orbit_replay as work
    import h3_survey as survey
    from depth.camera import Camera


class Survey(unittest.TestCase):
    def test_all_subsets_have_front_and_two_or_more_others(self):
        codes=survey.subsets(10)
        self.assertEqual(len(set(codes)),502)
        self.assertTrue(all(i&1 and i.bit_count()>=3 for i in codes))

    def test_odd_and_even_steps_use_the_sampled_pixel_centres(self):
        from types import SimpleNamespace
        c=Camera(np.eye(3),211.,np.array([33.2,71.5,-.4]))
        for size,stride in ((1023,3),(2046,6)):
            arr=np.zeros((size,18))
            probe=survey.Probe.from_view(SimpleNamespace(name='a',camera=c,foreground=arr,
                valid=arr,z=arr,normal=arr))
            expected=np.array([stride+stride//2,77*stride+stride//2,.6])
            np.testing.assert_allclose(probe.camera.project(c.unproject(expected)),[1,77,.6])

    def test_criteria_do_not_overwrite_each_other(self):
        rows=[dict(count=3,mask=m,average=v) for m,v in
              [(11,[.91,.56,.67]),(7,[.91,.49,.68]),(13,[.86,.52,.79])]]
        winners=survey.ranking(rows)['3']
        self.assertEqual([winners[t][0] for t in ('outline','depth','normal')],[7,11,13])


class Contract(unittest.TestCase):
    def setUp(self):
        self.cfg=work.read(work.CONTRACT)

    def test_orders_use_the_same_six_and_the_same_ten(self):
        self.assertEqual(work.validate(self.cfg),6)
        order=self.cfg['order']
        for values in (order[:-1],order[:-1]+[order[1]],order[::-1],
                       order[:5]+[order[6],order[5]]+order[7:]):
            with self.assertRaises(ValueError):
                work.validate(dict(self.cfg,order=values))

    def test_checks_must_be_distinct(self):
        for checks in ([], self.cfg['checks'][:1]*4):
            with self.assertRaises(ValueError):
                work.validate(dict(self.cfg,checks=checks))

    def test_pose_and_blue_triggers_remain_independent(self):
        pose=dict(angle=[-177,4],target=[180,0])
        frame=dict(rangeAxes=dict(pitch=3),turnCheck=dict(status="Consistent spans"),
                   edge=[dict(ratio=1.2)])
        self.assertEqual(work.flags(pose,frame),[])
        frame.update(edge=[dict(ratio=1.27)],light=dict(flag=True))
        self.assertEqual(work.flags(pose,frame),['Light imbalance','Check blue boundary'])
        reasons=work.flags(dict(pose,angle=[-164,-4]),dict(frame,edge=[]))
        self.assertEqual(len(reasons),4)
        self.assertIn("Missing edge samples",reasons)

    def test_json_key_sort_does_not_change_prefix_order(self):
        series=dict(builds={'B':'bbb','A':'aaa'},stages=[dict(log=dict(view=n)) for n in ('B','A')])
        self.assertEqual(work.ids(series),['bbb','aaa'])

    def test_changed_source_certificate_is_rejected(self):
        with self.assertRaisesRegex(ValueError,"Wrong pinned"):
            work.check_run(dict(schema=1,source="corrupt"),self.cfg,"valid")
