"""Only compare directions measured on the same side of an overlap."""
import unittest
from types import SimpleNamespace

import numpy as np

from tests.body_imports import study_imports
from tests.test_body_sensor import camera

with study_imports():
    import h3_web_fit as fit
    import h3_web_audit as audit
    from h3_front_occlusion import Track
    from depth.integration import projective, sampled, traces


class TraceTests(unittest.TestCase):
    def test_endpoints_and_bank(self):
        line = Track(2,20,np.linspace(22.,30.,19),1)
        offsets = np.array([-1.,-.25,.25,1.])
        for scale,stride in ((8,1),(16,4)):
            x,y,p = fit.parallel(line,scale,offsets,stride,1)
            self.assertEqual(p.shape,(*x.shape,2))
            self.assertTrue(np.all(np.diff(y)==stride))
            self.assertLessEqual(np.max(abs(line.signed(*p.transpose(2,0,1))-offsets[:,None])),.5/scale)
        with self.assertRaises(ValueError):
            fit.parallel(line,8,np.array([0.]),1,1)

    def test_missing_intermediate_or_same_plane(self):
        ids = np.array([[0,1,-1,2,3,4],[4,2,4,0,3,5]])
        field = np.zeros((*ids.shape,3))
        field[:,:,2] = 1.
        field[1,4] = 0.
        pairs,t = traces.chords(ids,field,2)
        np.testing.assert_array_equal(pairs,[[2,4],[2,0]])
        self.assertEqual(t.shape,(2,2,3))
        for step in (0,-1,6):
            with self.assertRaises(ValueError):
                traces.chords(ids,field,step)

    def test_reversed_bend_of_equal_magnitude(self):
        a = np.array([[[0.,0.,1.],[.2,0.,.98]]])
        self.assertEqual(fit.weights(a,a,"web")[0],0.)
        self.assertEqual(fit.weights(a,a[:,::-1],"web")[0],1.)
        self.assertEqual(fit.weights(a,a[:,::-1],"excess")[0],0.)

    def test_repeated_hits_and_nonadjacent_faces(self):
        xy = np.array([[0,0],[0,8],[8,8],[8,0],[4,4]],float)
        tri = np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
        z = np.full(5,.04)
        normal = np.tile([0.,0.,1.],(5,1))
        obj = projective.objective(xy,tri,camera(.9),z,z,z,np.ones(5),normal[:4],length=.003,gain=0.)
        guard = sampled.constrain(obj,normal,np.full(5,True))
        pairs = np.array([[0,2],[0,2],[3,1]])
        target = normal[pairs]
        target[1,0] = [.6,0.,.8]
        weight = np.array([.3,.1,1.])
        job = traces.constrain(guard,pairs,target,weight)
        w = job.start+np.arange(5)*.09
        value,grad,h = job.evaluate(w,True)
        self.assertAlmostEqual(job.evaluate(w,False),value,10)
        num = [(job.evaluate(w+e,False)-job.evaluate(w-e,False))/2.e-6
               for e in np.eye(5)*1.e-6]
        np.testing.assert_allclose(grad,num,atol=1.e-6)
        np.testing.assert_allclose(h.toarray(),h.toarray().T,atol=1.e-12)
        self.assertIs(traces.constrain(guard,pairs,target,weight*0.),guard)
        for arg in (weight*-1.,weight[:2],weight*np.nan):
            with self.assertRaises(ValueError):
                traces.constrain(guard,pairs,target,arg)
        with self.assertRaises(ValueError):
            traces.constrain(guard,pairs,target*0.,weight)

    def test_wide_centres_and_held_endpoints(self):
        core = np.ones((96,96),bool)
        core[:,48:]=False
        control = SimpleNamespace(core=core,inner=core,box=[0,0,96,96])
        tight = np.zeros((96,96,3))
        tight[...,2] = 1.
        with self.assertRaisesRegex(ValueError,"centres"):
            audit.sample_grid(tight,control,control.box,core.shape)
        normals,use = audit.sample_grid(tight,control,[0,0,128,128],core.shape)
        self.assertTrue(use.any())
        self.assertTrue(np.all(np.nonzero(use)[1]+6<36))
        np.testing.assert_allclose(normals[use,2],1.)
