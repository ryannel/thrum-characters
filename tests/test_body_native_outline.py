"""Photo contour fitting must preserve measured points on a projective chart."""
import unittest

import numpy as np

from tests.body_imports import study_imports
from tests.test_body_sensor import camera,plane

with study_imports():
    from depth.integration import outline


class PhotoOutline(unittest.TestCase):
    def setUp(self):
        self.mask=np.zeros((12,10),bool)
        self.mask[:,3:6]=True
        self.alpha=np.repeat(np.repeat(self.mask,4,0),4,1).astype("u1")*255
        self.xy=np.array([[2.6,4.],[5.3,6.]])

    def test_both_scan_directions_and_centres(self):
        for flip in (False,True):
            e=outline.crossings(self.xy[:,::-1],self.mask.T,self.alpha.T) if flip else outline.crossings(self.xy,self.mask,self.alpha)
            self.assertTrue(e.found.all() and e.inside.all())
            np.testing.assert_allclose(e.position,[.4,.3])
            np.testing.assert_allclose(e.target,.5)
            new=e.point+e.step*e.target[:,None]
            np.testing.assert_allclose(new[:,int(flip)],[2.5,5.5])

    def test_tied_weak_or_multiple_transitions_stay_on_original_geometry(self):
        for alpha in (np.full_like(self.alpha,200),126+(self.alpha>0).astype("u1")*3,
                      np.tile([0,255],(len(self.alpha),20)).astype("u1")):
            e=outline.crossings(self.xy,self.mask,alpha)
            self.assertFalse(e.found.any())
            np.testing.assert_array_equal(e.target,e.position)

    def test_never_cross_a_measured_ray(self):
        self.alpha[:,8:12]=255
        self.alpha[:,24:28]=255
        e=outline.crossings(self.xy,self.mask,self.alpha)
        self.assertTrue(e.found.all())
        self.assertFalse(e.inside.any())
        np.testing.assert_allclose(e.target,.94)
        for xy in (np.rint(self.xy),self.xy+.03,self.xy+1.,self.xy-3.):
            with self.assertRaises(ValueError):
                outline.crossings(xy,self.mask,self.alpha)
        with self.assertRaises(ValueError):
            outline.crossings(self.xy,self.mask,self.alpha[:-1])

    def test_plane_transfer_preserves_frozen_interior(self):
        xy=np.array([[20.,27.],[20.,40.],[40.,27.],[40.,40.]])
        tri=np.array([[0,1,2],[2,1,3]])
        free=np.array([False,False,True,True])
        n=np.array([.22,-.12,1.])
        n/=np.linalg.norm(n)
        shifted=xy.copy()
        shifted[free,0]+=[.3,-.24]
        for k in (0.,.9):
            c=camera(k)
            chart=np.column_stack([xy,plane(c,*xy.T,n)])
            answer,_=outline.transfer(c,chart,shifted,tri,free)
            np.testing.assert_array_equal(answer[~free],chart[~free])
            np.testing.assert_allclose(answer[:,2],plane(c,*shifted.T,n),atol=2.e-13,rtol=0.)
            with self.assertRaises(ValueError):
                outline.transfer(c,chart,shifted+1.,tri,free)
            with self.assertRaises(ValueError):
                outline.transfer(c,chart,shifted,tri,~free)
