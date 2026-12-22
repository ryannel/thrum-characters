"""Bounds on the additional normal tilt and the footprint of a finer solve."""
import unittest
import numpy as np
from tests.body_imports import study_imports

with study_imports():
    import h3_front_detail as detail


class Folds(unittest.TestCase):
    def test_limit_never_reverses_or_deletes_the_stronger_turn(self):
        theta=np.radians([-62.,-15.,0.,5.,20.,42.,77.])
        n=np.column_stack([np.zeros_like(theta),np.sin(theta),np.cos(theta)])
        base=np.ones_like(n)*[0.,0.,1.]
        actual=detail.limit_angle(base,n,21.)
        np.testing.assert_allclose(np.linalg.norm(actual,axis=-1),1.,atol=1.e-6)
        np.testing.assert_allclose(np.degrees(np.arctan2(actual[:,1],actual[:,2])),
                                   [-21.,-15.,0.,5.,20.,21.,21.],atol=1.e-5)
        np.testing.assert_allclose(detail.limit_angle(base,n,180.),n,atol=1.e-6)
        with self.assertRaises(ValueError):
            detail.limit_angle(base,n,-.1)

    def test_boundary_keeps_the_same_physical_width(self):
        a,b=[detail.margin(np.ones((48*i,64*i),bool),i) for i in [2,4]]
        np.testing.assert_allclose(a[:48,:64],b[1:96:2,1:128:2])
        self.assertEqual(a[:12].max(),0.)
        self.assertEqual(a[36,36],1.)
        with self.assertRaises(ValueError):
            detail.margin(a>0,3)

    def test_only_a_supported_turn_can_move_the_plane(self):
        m=np.ones((88,88),bool)
        base=np.full((*m.shape,3),[0.,0.,1.])
        data=dict(z=np.zeros(m.shape),target=np.full_like(base,[0.,.5,.8660254]),domain=m,
                  drive=base,raw=base,strength=m.astype(float),scale=2000.)
        disp=detail.displacement(data,2,21.,.004)
        self.assertTrue(np.all(disp[:12]==0))
        self.assertGreater(disp[56,44],0.)
        self.assertLess(disp[32,44],0.)
        data["strength"][:]=0.
        self.assertFalse(detail.displacement(data,2,21.,.004).any())
