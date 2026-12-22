"""Camera tests on public HM08. No character files, generator or network."""
from hashlib import sha256
import unittest

import numpy as np
from PIL import Image

from tests.body_imports import study_imports

with study_imports():
    import h3_pose_study as study
    import h3_pose_plan as plan
    import h3_pose_review as review
    import h3_rig_front as capture
    import h3_pose_lines as lines
    import h3_framed as signed


class PoseStudy(unittest.TestCase):
    def test_signed_design_first_and_pose_without_torso(self):
        pair=signed.TAKES["bones"]
        spec=pair.specification()
        self.assertEqual(spec["guides"],["signed.png","pose.png"])
        self.assertEqual(pair.INPUTS["signed.png"],capture.h3.DESIGN)
        self.assertEqual(pair.INPUTS["pose.png"],sha256(lines.payload()).hexdigest())
        self.assertIn("Both eyes are open",spec["prompt"])
        self.assertIn("opaque",spec["prompt"])
        self.assertEqual(spec["seed"],capture.specification()["seed"])
        diagram=np.asarray(lines.diagram())
        self.assertTrue((diagram.max(2)==diagram.min(2)).all())
        # At waist height only the centre line passes through the trunk.
        self.assertLess((diagram[555,390:634,0]<210).sum(),24)
        xyz,tips=study.body(*study.POSES["open"])
        c,*_=study.scene(xyz,(0,0),1024)
        x,y=np.rint(c.project(tips.reshape(-1,3))[:,:2]).astype(int).T
        self.assertTrue((diagram[y,x,0]==106).all())
        self.assertFalse(np.array_equal(diagram,lines.diagram((45,-55))))

    def test_exact_occluder_and_backface_do_not_count(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0.]],float)
        # Second face only just covers the centre, with no raster dependency.
        xyz=np.vstack([v,(v-v.mean(0))*.001+v.mean(0)+[0,0,1],v+[2,0,0],v+[4,0,0]])
        t=np.arange(12).reshape(4,3)
        t[2]=t[2,::-1]
        keep=np.ones(4,bool)
        measured=study.visible_centres(xyz,t,np.eye(3),keep)
        np.testing.assert_array_equal(measured,[False,True,False,True])
        self.assertFalse(study.visible_centres(xyz,t,np.eye(3),~keep).any())
        keep[1]=False
        self.assertFalse(study.visible_centres(xyz,t,np.eye(3),keep)[0])

    def test_fanning_keeps_joint_locations_and_leg_shape(self):
        v,_,j,_,_=study.source()
        p=study.joints(*study.POSES["open"])
        xyz,tips=study.body(*study.POSES["open"])
        np.testing.assert_allclose(xyz[v[:,1]<0],v[v[:,1]<0],atol=1.e-11)
        for arm in study.SIDES:
            for part in ("Arm","ForeArm","Hand"):
                r,d=p[arm+part]
                a=j[arm+part][0]
                np.testing.assert_allclose(r@a+d,a,atol=1.e-11)
        np.testing.assert_allclose(tips[0]*[-1,1,1],tips[1],atol=.003)
        self.assertTrue(np.all(np.isfinite(xyz)))

    def test_same_profile_but_open_distal_gaps(self):
        def read(name,view,w=682):
            return study.view(study.body(*study.POSES[name]),study.VIEWS[view],w)[0]
        stock=read("stock","left")
        wrist=read("open","left")
        self.assertLess(abs(wrist["blocked"]["trunk"]-stock["blocked"]["trunk"]),.2)
        self.assertLess(stock["blocked"]["waist"],read("straight","left")["blocked"]["waist"]*.5)
        self.assertLess(abs(wrist["blocked"]["trunk"]-read("open","left",1364)["blocked"]["trunk"]),.3)
        front=read("open","front")
        self.assertEqual(front["figure"],read("stock","front")["figure"])
        self.assertGreater(min(min(a) for a in front["gaps"].values()),4.)
        self.assertIn(0,read("stock","front")["gaps"]["Left"])
        self.assertLess(read("wide","front")["figure"],front["figure"]*.75)

    def test_guide_is_monochrome_and_independent_of_overlay(self):
        body=study.body(*study.POSES["open"])
        colour,grey,box=review.layers(body,(0,0))
        self.assertFalse(np.array_equal(colour,grey))
        self.assertTrue((grey.max(axis=2)==grey.min(axis=2)).all())
        self.assertEqual(sha256(capture.native_png(Image.fromarray(grey))).hexdigest(),capture.POSE)
        self.assertTrue((np.unique(grey[:170])==[183,245]).all())
        self.assertLessEqual(abs(box[3]-.925*len(grey)),1)

    def test_screen_counts_unique_rays_and_separates_repeat_views(self):
        cases=plan.families()
        self.assertEqual(len(cases),191)
        for k,r in cases.items():
            self.assertEqual(len(r),len(set(r)),k)
            self.assertIn((0,0),r)
        selected="all-55-55-45"
        result=plan.screen("open",{k:cases[k] for k in ("Original",selected)})
        self.assertLess(result["Original"]["chin"][0],60)
        self.assertGreater(result[selected]["chin"][1],98)
        self.assertGreater(result[selected]["crown"][1],90)
        for name,(once,twice) in result[selected].items():
            self.assertGreaterEqual(once,twice)
            self.assertLessEqual(once,100)
        self.assertEqual(len(plan.shifted({"one":cases[selected]})),9)
