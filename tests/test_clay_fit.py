"""Small synthetic checks for the disconnected-from-Studio clay study."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from clay import curves, lips, metrics, strain
from clay.anchors import coordinates
from clay.fit import select, signed_area, validate_motion
from clay.observations import Panel, unpack
from clay.project import Camera, normal_field
from clay.rig import skin
from clay.volume import visible_side
from multifit import depth_scale


class Evidence(unittest.TestCase):
    def test_injected_held_map_fails_even_without_its_colour_plate(self):
        with tempfile.TemporaryDirectory() as work:
            folder=Path(work)
            p=folder/'fit.npz'
            np.savez(p,front_points=np.zeros((478,2)),below_normal=np.zeros((2,2,3)))
            stamp={'fit':sha256(p.read_bytes()).hexdigest()}
            (folder/'source.json').write_text(json.dumps(stamp))
            with self.assertRaisesRegex(ValueError,'Mixed'):
                unpack(folder)
            p.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed'):
                unpack(folder)

    def test_bad_field_does_not_discard_an_independent_map(self):
        im=np.zeros((120,100,3),np.uint8)
        m=np.zeros(im.shape[:2],bool)
        m[14:100,18:80]=True
        good=im.copy()
        good[m]=[202,125,40]
        good[40:70,28:63]=[64,213,225]
        displaced=np.roll(good,22,axis=1)
        p=Panel('front',im,m)
        p.calibrate(displaced,good)
        self.assertIsNone(p.depth)
        self.assertIsNotNone(p.normal)
        q=Panel('front',im,m)
        q.calibrate(good,displaced)
        self.assertIsNotNone(q.depth)
        self.assertIsNone(q.normal)
        flat=good.copy()
        flat[m]=[128,128,255]
        q.calibrate(good,flat)
        self.assertIsNone(q.normal)

    def test_weak_or_inverted_depth_is_ignored(self):
        x=np.linspace(0,1,200)
        self.assertEqual(depth_scale(np.ones_like(x),x)[2],0)
        self.assertEqual(depth_scale(x,-x)[2],0)
        self.assertGreater(depth_scale(x,4*x+2)[2],.99)

    def test_normal_signs_are_frozen_across_builds(self):
        n=np.tile([.6,0.,.8],(10,10,1)).astype('f')
        p=Panel('front',n,np.ones((10,10),bool),normal=n)
        xy=np.full((7,2),4.)
        target=np.tile([-.6,0.,.8],(7,1))
        good=np.ones(7,bool)
        actual=normal_field(p,xy,target,good)
        np.testing.assert_allclose(actual,target,atol=1.e-6)
        np.testing.assert_allclose(normal_field(p,xy,target*[-1,1,1],good),actual)

    def test_left_facing_shows_positive_x_ear(self):
        for yaw,expected in [(-90,1),(90,0)]:
            cam=Camera(32,32,1.,yaw,0.)
            points=np.array([[-70,0,-80],[70,0,-80]])
            self.assertEqual(visible_side(cam),expected)
            self.assertEqual(np.argmax(cam.project(points)[:,2]),expected)
            np.testing.assert_allclose(cam.R.T@cam.R,np.eye(3),atol=1.e-12)

    def test_front_span_is_not_an_anisotropic_warp(self):
        p=np.zeros((478,2))
        p[[468,473]]=[[44,20],[104,20]]
        p[4]=[74,50]
        v,c,s=coordinates(p,64)
        np.testing.assert_allclose(v[[468,473,4]],[[-32,0],[32,0],[0,-32]])
        with self.assertRaises(ValueError):
            coordinates(p*0.,64)


class Decisions(unittest.TestCase):
    def test_disagreeing_profiles_have_less_authority(self):
        a=np.ones(50)
        self.assertGreater(curves.consensus([a,a],62)[20],
                           curves.consensus([a-5,a+5],62)[20])
        np.testing.assert_allclose(curves.consensus([a,-a],62),0)

    def test_hiding_a_poor_observation_cannot_win(self):
        def row(error):
            return {'relativeDepthMm':{'mean':error,'median':error}}
        before={'front':row(1.),'side':row(10.)}
        after={'front':row(.5),'side':{}}
        new=metrics.values(after,metrics.channels(before))
        self.assertTrue(np.isinf(metrics.compare(new,metrics.values(before))))
        self.assertTrue(np.isinf(metrics.compare({'x':np.nan},{'x':1})))
        self.assertGreater(metrics.compare({'x':.01,'y':2.},{'x':1,'y':1}),1.)

    def test_noop_and_unsafe_full_step(self):
        def trial(goal):
            return select(np.zeros(1),np.ones(1),(1.,.5,0.),
                          lambda x:{'loss':float(abs(x[0]-goal))},
                          lambda x:dict(ok=bool(x[0]<1)))
        self.assertEqual(trial(0)[1]['selected'],0.)
        self.assertEqual(trial(1)[1]['selected'],.5)
        self.assertEqual(trial(.25)[1]['selected'],0.)

    def test_closure_respects_an_open_mouth(self):
        # A pair of horizontal rectangles separated by one model mm.
        t=np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7]])
        v=np.array([[-30, .5,0],[30,.5,0],[30,20,0],[-30,20,0],
                    [-30,-20,0],[30,-20,0],[30,-.5,0],[-30,-.5,0]])
        p=np.zeros((478,2))
        for loop in (lips.UPPER,lips.LOWER):
            p[loop,0]=np.linspace(-25,25,len(loop))
        d,original=lips.closure(v,t,p,62.)
        self.assertGreater(original['meanGapMm'],.9)
        # Sample vertices actually on the midline, away from the closed ends.
        extra=np.array([[0.,.5,0.],[0.,-.5,0.]])
        test=np.vstack([v,extra])
        d,_=lips.closure(test,t,p,62.)
        self.assertLess(d[-2,1],-.2)
        self.assertGreater(d[-1,1],.2)
        self.assertGreater((test+d)[-2,1],(test+d)[-1,1])
        p[lips.UPPER[1:-1],1]=1.
        p[lips.LOWER[1:-1],1]=-1.
        d,_=lips.closure(test,t,p,62.)
        self.assertAlmostEqual(d[-2,1]-d[-1,1],0.)


class Safety(unittest.TestCase):
    def test_local_gradient_limit_leaves_other_triangle_and_locks_alone(self):
        v=np.array([[0.,0.,0.],[1,0,0],[0,1,0],[4,0,0],[5,0,0],[4,1,0]])
        t=np.array([[0,1,2],[3,4,5]])
        d=np.zeros_like(v)
        d[1,0]=-2.
        d[3:]=[0.,3.,1.]
        self.assertLess(signed_area(v,v+d,t),0.)
        locked=np.array([True,False,True,False,False,False])
        fixed,stats=strain.limit(v,t,d,locked)
        self.assertLessEqual(stats['after'],.65)
        np.testing.assert_array_equal(fixed[locked],d[locked])
        np.testing.assert_allclose(fixed[3:],d[3:])
        self.assertGreater(signed_area(v,v+fixed,t),0)
        np.testing.assert_allclose(strain.limit(v*10,t,d*10,locked)[0],10*fixed)

    def test_weights_keep_neck_and_head_when_other_bones_compete(self):
        w=np.array([[.03,.07,.30,.25,.20,.15]])
        indices,weights=skin(w,['Head','Neck','A','B','C','D'])
        out=np.zeros_like(w)
        np.add.at(out[0],indices[0],weights[0])
        np.testing.assert_allclose(out[:,:2],w[:,:2])
        self.assertAlmostEqual(out.sum(),1.)
        with self.assertRaises(ValueError):
            skin(w*0.,['Head','Neck','A','B','C','D'])

    def test_motion_cannot_pass_on_a_bad_intermediate_pose(self):
        ok=dict(intersections=0,minAreaRatio=.76,maxAreaRatio=1.3)
        for key,value in [('intersections',1),('minAreaRatio',0.),('maxAreaRatio',np.nan)]:
            with self.assertRaisesRegex(ValueError,'Nod50'):
                validate_motion({'poses':{'Rest':ok,'Nod50':dict(ok,**{key:value}),'Nod':ok}})
