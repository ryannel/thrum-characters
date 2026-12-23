"""Recover two known surfaces independently at a depth step and keep the full boundary."""
import unittest

import numpy as np
from scipy import sparse
from tests.body_imports import study_imports

with study_imports():
    import h3_banks_local as local
    from depth.integration import layers
    from depth.rays import face_geometry
    from depth.section import Portrait


def ledge(k=.34):
    camera = Portrait(np.eye(3),1100.,[12.,15.,0.],[8.,13.],k)
    y,x = np.indices((30,24))
    cell = np.arange(x.size).reshape(x.shape)
    a,b,c,d = [q.ravel() for q in (cell[:-1,:-1],cell[1:,:-1],
                                  cell[:-1,1:],cell[1:,1:])]
    faces = np.vstack((np.column_stack((a,b,c)),np.column_stack((b,d,c))))
    faces = faces[(y.ravel()[faces].min(1)>=15)|(y.ravel()[faces].max(1)<15)]
    truth = np.where(y<15,.020,-.020)+.0001*x-.00004*y
    chart = np.column_stack((x.ravel(),y.ravel(),truth.ravel()))
    n = face_geometry(camera.unproject(chart),faces)[0]
    distance = np.abs(chart[:,1]-14.5)
    chart[distance<1.,2] = .0
    return dict(camera=camera,chart=chart,faces=faces,target=n,distance=distance,
                face_distance=np.abs(chart[faces,1].mean(1)-14.5),
                measured=np.ones(x.size,bool),first=truth.ravel().copy()),truth.ravel()


class VisibleNormals(unittest.TestCase):
    def test_solve_does_not_span_the_step(self):
        for k in (0.,.34):
            setup,z = ledge(k)
            selected,after = layers.project(**setup)
            self.assertTrue(np.all(setup["distance"][selected]<6))
            np.testing.assert_array_equal(np.flatnonzero(setup["distance"]<6),selected)
            self.assertLess(float(abs(after-z[selected]).max()),.00014)
            # Changing the lower side cannot change the measured top at all.
            top = setup["chart"][:,1]<15
            setup["chart"][~top,2] += .003
            _,again = layers.project(**setup)
            np.testing.assert_allclose(again[top[selected]],after[top[selected]],atol=1.e-12,rtol=0.)

    def test_limit_applies_to_measured_heights(self):
        setup,z = ledge()
        close = setup["distance"]<1.
        setup["first"][close] = 0.
        setup["measured"][:24] = False
        ids,out = layers.project(**setup,limit=.008)
        self.assertLessEqual(float(abs(out-setup["first"][ids]).max()),.00800001)
        self.assertTrue((abs(out[close[ids]])>.00799).all())
        with self.assertRaises(ValueError):
            layers.project(**setup,limit=-1.)
        setup["target"][7] = 0.
        with self.assertRaises(ValueError):
            layers.project(**setup)

    def test_release_an_incorrect_initial_bound(self):
        # The unconstrained solution is (-1, 3). Capping the second component
        # at one makes the first component interior again.
        a = sparse.csr_matrix([[2.,1.4],[1.4,2.]])
        rhs = a@np.array([-1.,3.])
        x = layers.bounded_system(a,rhs,np.zeros(2),np.ones(2))
        np.testing.assert_allclose(x,[.4,1.],atol=1.e-12)
        with self.assertRaises(ValueError):
            layers.bounded_system(a,rhs,np.ones(2),np.zeros(2))

    def test_register_head_range_without_using_hidden_samples(self):
        y,x = np.indices((32,28))
        raw = .3+.00004*(x-13.)**2+.00003*y*y
        ref = .212-.6*raw+.0002*x-.0003*y
        keep = (x>8)&(y<28)
        labelled = np.where(keep,ref,.5)
        recovered,params = local.align(x,y,raw,labelled,keep)
        np.testing.assert_allclose(params,[.212,-.6,.2,-.3],atol=1.e-10)
        np.testing.assert_allclose(recovered,ref,atol=1.e-10)
        with self.assertRaises(ValueError):
            local.align(x,y,raw,-ref,keep)
        with self.assertRaises(ValueError):
            local.align(x,y,np.ones_like(raw),ref,keep)
