"""An inferred smile transfers supported pressure only within the moving fold."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from smile_pressure import disputed,shoulders


class FoldResponse(unittest.TestCase):
    def setUp(self):
        self.u=np.linspace(-3.4,3.4,69)
        self.albedo=np.full((4,len(self.u),3),160.)
        self.stripe=abs(self.u)<.6

    def test_requires_both_shoulders_and_existing_pigment(self):
        p=self.albedo.copy()
        p[:,self.stripe]=[119.,82.,57.]
        # Only one shoulder has evidence. A compressed corner adjacent
        # to a mouth opening or a beard is not a measured warm shadow.
        p[1,self.u<0]=[100.,70.,45.]
        p[2,self.stripe]=[78.,78.,78.]
        p[3,self.stripe]=[34.,57.,80.]
        response=shoulders(p,self.albedo,self.u)
        self.assertLess(response[0,0],0.)
        self.assertGreater(response[0,2],0.)
        self.assertLessEqual(np.max(abs(response)),1.)
        np.testing.assert_array_equal(response[1:],0.)
        np.testing.assert_array_equal(shoulders(p,p,self.u),0.)
        np.testing.assert_allclose(shoulders(p[:,::-1],self.albedo,self.u),response)

    def test_distinct_person_keeps_a_weaker_or_missing_signal(self):
        p=self.albedo.copy()
        p[:,self.stripe]=[135.,85.,60.]
        partial=(p+self.albedo)*.5
        a=shoulders(p,self.albedo,self.u)
        b=shoulders(p,partial,self.u)
        self.assertTrue(np.all(abs(b)<=abs(a)))
        np.testing.assert_array_equal(shoulders(self.albedo,p,self.u),0.)

    def test_integration_respects_signed_motion_and_pinned_regions(self):
        curve=np.zeros((9,13),'f')
        curve[:,6]=-70.
        where=np.where(np.ones_like(curve))
        weight=np.ones(where[0].shape)
        path=np.tile([3.,0.],(len(weight),1))
        def evaluate(d):
            return disputed(curve,where,weight,d).reshape(curve.shape)
        soft=evaluate(path)
        self.assertTrue(np.all(soft[:,6]>curve[:,6]))
        self.assertTrue(np.all(soft[:,6]<0.))
        np.testing.assert_allclose(soft,evaluate(-path),atol=1.e-6)
        np.testing.assert_array_equal(evaluate(0.*path),curve)
        np.testing.assert_allclose(evaluate(path[:,::-1]),curve,atol=1.e-5)
        # An unsupported sharp line cannot leak into its neighbours.
        weight[where[1]==6]=0.
        np.testing.assert_array_equal(evaluate(path),curve)

    def test_uniform_pressure_stays_uniform_at_an_irregular_boundary(self):
        rng=np.random.default_rng(411)
        a=np.full((11,14),-45.,'f')
        pixels=np.where(rng.random(a.shape)>.37)
        m=rng.random(len(pixels[0]))
        step=rng.standard_normal((len(m),2))*3.
        result=disputed(a,pixels,m,step)
        np.testing.assert_allclose(result,-45.,atol=.00002)


if __name__=='__main__':unittest.main()
