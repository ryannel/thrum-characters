"""An arbitrary ray tie cannot decide which directions constrain a face."""
import unittest
from types import SimpleNamespace
import numpy as np

from tests.body_imports import study_imports
from tests.test_body_sensor import camera

with study_imports():
    import h3_fan_fit as body
    from h3_fan_audit import pack,angular_bins
    from depth.integration import fan,projective,pinned
    from depth.rays import face_geometry


class Corners(unittest.TestCase):
    xy = np.array([[0,0],[0,20],[20,20],[20,0],[10,10]],float)
    faces = np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
    z = np.array([0.,0.,0.,0.,.002])

    def setUp(self):
        self.cam = camera(.9)
        self.pos = self.cam.unproject(np.column_stack([self.xy,self.z]))
        self.normals = face_geometry(self.pos,self.faces)[0]
        self.measured = np.array([[0.,0.,1.],[.05,0.,1.],[0.,.1,1.],
                                [-.1,0.,1.],[.05,.05,1.]])
        self.measured /= np.linalg.norm(self.measured,axis=1,keepdims=True)
        self.base = projective.objective(self.xy,self.faces,self.cam,self.z,self.z,self.z,
                                        np.ones(5),self.measured[self.faces].sum(axis=1),gain=0.)

    def test_adjacent_extremes_ignore_face_order(self):
        lo,hi = fan.bounds(self.faces,self.measured,self.normals)
        rev = fan.bounds(self.faces[::-1],self.measured,self.normals[::-1])
        np.testing.assert_array_equal(lo,rev[0])
        np.testing.assert_array_equal(hi,rev[1])
        cos = self.normals@self.measured[4]
        self.assertAlmostEqual(lo[4],cos.min())
        self.assertAlmostEqual(hi[4],cos.max())
        self.assertGreater(hi[4],lo[4])
        with self.assertRaises(ValueError):
            fan.bounds(self.faces+1,self.measured,self.normals)

    def test_packed_angles_and_missing_targets(self):
        domain = np.array([[True,True,True,False,True,False]])
        view = SimpleNamespace(valid=np.array([[True,True,False,True,False,False]]),
                               foreground=np.array([[True,True,True,True,False,False]]))
        best = angular_bins(np.cos(np.deg2rad([1.,7.])))
        worst = angular_bins(np.cos(np.deg2rad([12.,32.])))
        code = pack(view,domain,worst,best)
        np.testing.assert_array_equal(code,[[6,11,3,2,1,0]])
        with self.assertRaises(ValueError):
            pack(view,domain,best,worst)

    def test_angle_gradient_in_transition_and_away(self):
        job = fan.constrain(self.base,self.measured)
        w = job.start+np.array([.03,-.01,-.02,.04,.05])
        value,grad,hessian = job.evaluate(w,True,chunk=1)
        self.assertAlmostEqual(value,job.evaluate(w,False),places=10)
        self.assertGreater(np.linalg.eigvalsh(hessian.toarray()).min(),0.)
        step = 1.e-5
        raw = [(job.evaluate(w+step*v,False)-job.evaluate(w-step*v,False))/(2*step)
               for v in np.eye(len(w))]
        np.testing.assert_allclose(grad,raw,atol=1.e-6,rtol=1.e-6)
        np.testing.assert_allclose(hessian.toarray(),hessian.T.toarray(),atol=1.e-9)
        fitted,trace = pinned.solve(job,np.arange(5)==4,passes=4)
        np.testing.assert_array_equal(fitted[:4],self.z[:4])
        self.assertLess(trace[-1],trace[0])

    def test_zero_weight_and_invalid_normal(self):
        off = fan.constrain(self.base,self.measured,gain=0.)
        expected = self.base.evaluate(off.start,True)
        actual = off.evaluate(off.start,True)
        self.assertEqual(expected[0],actual[0])
        np.testing.assert_array_equal(expected[1],actual[1])
        np.testing.assert_array_equal(expected[2].toarray(),actual[2].toarray())
        with self.assertRaises(ValueError):
            fan.constrain(self.base,np.zeros_like(self.measured))
        with self.assertRaises(ValueError):
            fan.constrain(self.base,self.measured,width=0.)

    def test_one_cycle_preserves_shared_high_frequencies(self):
        y,x = np.indices((32,32))
        mean = .04+.002*(x%2)-.001*(y%2)
        view = SimpleNamespace(z=mean,valid=np.ones(mean.shape,bool),camera=self.cam)
        for key in ("average","corners","cycle"):
            np.testing.assert_array_equal(body.anchor(view,mean,key),mean)
        view.z = mean+.00055
        plain = body.anchor(view,mean,"cycle")-mean
        view.z = mean+.00055+.008*np.sin(2.*np.pi*x/8)
        phase = body.anchor(view,mean,"cycle")-mean
        self.assertTrue((phase[5:-5,5:-5]<plain[5:-5,5:-5]).all())
        self.assertTrue((phase[5:-5,5:-5]>0.).all())
        with self.assertRaises(ValueError):
            body.anchor(view,mean,"fit")

    def test_no_edits_inside_a_window_or_across_a_gap(self):
        measured = np.ones((48,32),bool)
        mask = measured.copy()
        mask[6,17] = False
        active = body.free_area(mask.shape,mask,measured,[(2000,3100,3800,5900)])
        self.assertTrue(active[9,8])
        self.assertFalse(active[10,21])
        self.assertFalse(active[18:32,12:22].any())
        with self.assertRaises(ValueError):
            body.free_area(mask.shape,mask,measured,[(-1,5,20,20)])
