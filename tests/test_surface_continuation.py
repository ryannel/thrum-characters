"""Agreement, occlusion and local excess turn over a change of metric units."""
from dataclasses import replace
import unittest
import numpy as np
from tests.test_surface_relief_support import relief, views
from continuation import correct, support
from integrate_flow import project
from depth.section import raster_camera


def duplicate():
    v, w, t = relief()
    extra=w.copy()
    p=np.roll((w-v)[:-1,2].reshape(-1,96),10,axis=1).ravel()
    extra[:-1,0]+=.61*p
    extra[:-1,2]+=.79*p
    return v,w,extra,t


class TestContinuation(unittest.TestCase):
    def test_exact_input_is_fixed_including_the_real_feature(self):
        v,w,t=relief()
        for scale in (.02,1.,120.):
            for target in (v,w):
                x=target*scale
                dx,info=correct(x,t,views(target,t,scale),scale)
                self.assertEqual(info["affected"],0)
                np.testing.assert_array_equal(dx,0)

    def test_only_the_duplicate_fold_moves(self):
        v,w,x,t=duplicate()
        ridge=w[:,2]-v[:,2]>.04
        normalized=None
        for scale in (.02,1.,120.):
            with self.subTest(scale=scale):
                images=views(w,t,scale)
                dx,info=correct(x*scale,t,images,scale)
                self.assertEqual(info["status"],0)
                self.assertLess(info['relative'],.00004)
                dx/=scale
                self.assertLess(np.linalg.norm(x+dx-w),.35*np.linalg.norm(x-w))
                self.assertLess(np.linalg.norm(dx[ridge],axis=1).max(),.001)
                if normalized is not None:
                    np.testing.assert_allclose(dx,normalized,atol=.00002)
                normalized=dx

    def test_no_invented_support_or_fitting_to_depth_alone(self):
        v,w,x,t=duplicate()
        before=views(w,t,1.)
        partial=[replace(e,valid=np.zeros_like(e.domain)) for e in before]
        altered=[replace(e,z=e.z+1.) for e in before]
        for points,images in [(x,[]),(x,partial),(w,altered)]:
            dx,info=correct(points,t,images,1.)
            np.testing.assert_array_equal(dx,0)
            self.assertEqual(info['affected'],0)

    def test_observed_extents_survive_in_each_direct_view(self):
        v,w,x,t=duplicate()
        images=views(w,t,1.)
        dx,info=correct(x,t,images,1.)
        hard,soft=support(x,t,images)
        self.assertGreater(info['direct'],0)
        self.assertGreater(info['oblique'],0)
        np.testing.assert_array_equal(dx[hard],0)
        for e in [images[i] for i in (0,3,4)]:
            def hits(v):
                c=e.camera
                h,*_=raster_camera(c,np.float32(c.project(v)),t,*e.z.shape[::-1],exterior_only=True)
                return h>=0
            self.assertEqual(int((e.domain & hits(x) & ~hits(x+dx)).sum()),0)

    def test_no_silent_iteration_limit(self):
        v,w,x,t=duplicate()
        with self.assertRaisesRegex(ValueError,'converge'):
            correct(x,t,views(w,t,1.),1.,solve=dict(sweeps=1))

