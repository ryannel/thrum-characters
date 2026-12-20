"""An angular colour handoff cannot assume a complete profile at the ear rim."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from profile_ear import RIDGE_SIGMA_MM,limit_support


class ProfileTransfer(unittest.TestCase):
    def test_flag_points_to_an_available_view_of_the_correct_side(self):
        from review import ear_observation
        images={'front.png','scan/west.png','scan/east.png'}
        self.assertEqual(ear_observation(images,'right10'),'scan/east.png')
        self.assertEqual(ear_observation(images,'left145'),'scan/west.png')
        images.remove('scan/east.png')
        self.assertEqual(ear_observation(images,'right20'),'front.png')
        self.assertEqual(ear_observation(set(),'right10'),'pinna')
        images.add('scan/ears.png')
        self.assertEqual(ear_observation(images,'left10'),'scan/ears.png')

    def trace(self,step,offset=0.,scale=1.):
        x=np.arange(-5*step,8*step+1)*RIDGE_SIGMA_MM/step
        p=np.stack([x,x*0.,x*0.+offset],1)
        n=np.tile([0.,1.,0.],(len(x),1))
        w=scale*(x>0.)
        return x,p,n,w

    def test_limit_sharp_exposure_change_at_two_sample_densities(self):
        for rate in [4,13]:
            x,p,n,w=self.trace(rate)
            copy=w.copy()
            y=limit_support(p,n,x*0.,w,8.)
            self.assertTrue(np.all((y>=0.)&(y<=w)))
            self.assertTrue(np.all(np.diff(y)>=0.))
            np.testing.assert_array_equal(w,copy)
            self.assertAlmostEqual(float(y[6*rate]),.5)
            np.testing.assert_array_equal(y[x>=2*RIDGE_SIGMA_MM],1.)
            # A change in the profile exposure must not create another
            # profile-width contour where this camera disappears.
            self.assertLess(float(np.max(abs(np.diff(y)))),.4)

    def test_weak_observation_cannot_gain_support(self):
        x,p,n,w=self.trace(8,scale=.1)
        y=limit_support(p,n,x*0.,w,8.)
        self.assertTrue(np.all(y<=w))
        np.testing.assert_array_equal(y[x>=RIDGE_SIGMA_MM],w[x>=RIDGE_SIGMA_MM])

    def test_opposite_ear_fold_and_disjoint_skin_do_not_interfere(self):
        x,p,n,w=self.trace(4)
        live=(x>0)
        far=p.copy()
        far[live,2]+=20.
        others=n.copy()
        others[live]*=-1.
        for point,normal in [(p,others),(far,n)]:
            np.testing.assert_array_equal(limit_support(point,normal,x*0.,w,8.),w)

    def test_complete_blank_and_outside_views_are_unchanged(self):
        x,p,n,w=self.trace(4)
        for c in [w*0.,.3+.7*w]:
            np.testing.assert_array_equal(limit_support(p,n,x*0.,c,8.),c)
        np.testing.assert_array_equal(limit_support(p,n,x*0.+8.,w,8.),w)

    def test_pose_mirroring_and_camera_change_of_basis(self):
        x,p,n,w=self.trace(5)
        Q=np.array([[0.,0.,1.],[1.,0.,0.],[0.,-1.,0.]])
        a=limit_support(p,n,x*0.,w,8.)
        b=limit_support(p@Q+[3.,11.,-2.],n@Q,x*0.,w,8.)
        np.testing.assert_allclose(a,b)
