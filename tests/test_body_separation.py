"""Paired open edges keep their depth order in the presence of conflicting normals."""
import unittest

import numpy as np
from scipy import sparse
from tests.body_imports import study_imports

with study_imports():
    import h3_patch_controls as controls
    from depth.integration import pinned, separation
    from depth.rays import face_geometry


def paired(k):
    cam = controls.fixture(k)[0]["camera"]
    a,b = np.indices((19,10))
    i = np.arange(a.size).reshape(a.shape)
    p,q,r,s = (x.ravel() for x in (i[:-1,:-1],i[1:,:-1],i[:-1,1:],i[1:,1:]))
    f = np.vstack((np.c_[p,q,r],np.c_[q,s,r]))
    f = np.vstack((f,f+i.size))
    x,y = np.r_[b-9,b].ravel(),np.r_[a,a].ravel()
    target = np.where(x>0.,.079,.077)+.0001*x
    target[a.size:] += np.where(x[a.size:]==0.,.002,0.)
    fade = np.exp(-x**2/4.)*np.sin(y*np.pi/18.)
    xy = np.c_[x+40,y+57]
    start = target+fade*np.repeat([-.00055,.00055],a.size)
    normals = face_geometry(cam.unproject(np.c_[xy,target]),f)[0]
    boundary = np.zeros(len(x),bool)
    boundary[pinned.boundary(f,len(x))] = True
    return cam,np.c_[xy,start],f,normals,boundary,~boundary,target


class Separation(unittest.TestCase):
    def test_sample_does_not_cross_a_contact_or_extend_beyond_its_tip(self):
        x = np.arange(21.)
        edge = np.c_[x,2.*x]
        tangent = np.array([1.,2.])/np.sqrt(5.)
        normal = np.array([2.,-1.])/np.sqrt(5.)
        samples = edge[10]+np.array([-.2,.2,1.2])[:,None]*normal
        samples = np.vstack((samples,edge[20]+tangent+.1*normal))
        query,use = separation.one_side(samples,edge)
        np.testing.assert_equal(use,[True,True,False,False])
        np.testing.assert_allclose(query[:2],edge[10]+[-normal,normal])
        np.testing.assert_equal(query[2:],samples[2:])
        with self.assertRaises(ValueError):
            separation.one_side(samples,edge[:5])

    def test_conflicting_planes_can_move_together(self):
        I = sparse.eye(3,format="csr")
        pairs = np.array([[0,1]])
        # Desired increments reverse the gap. A shared translation stays free.
        v = separation.ordered(I,np.array([3.,-1.,4.]),pairs,np.array([1.5]),np.array([.5]))
        np.testing.assert_allclose(v,[1.5,.5,4.])
        v = separation.ordered(I,np.array([-3.,-1.,4.]),pairs,np.array([1.5]),np.array([.5]))
        np.testing.assert_allclose(v,[-3.,-1.,4.])

    def test_recovers_both_slopes_with_no_rim_motion(self):
        for k in (0.,.34):
            cam,chart,faces,normals,rim,measured,target = paired(k)
            pairs = separation.twins(chart,rim)
            self.assertEqual(len(pairs),19)
            for direction,steps in ((0.,0),(12.,3)):
                opts = separation.Options(inner=4.,reach=7.,direction=direction,steps=steps)
                ids,z = separation.fit(cam,chart,faces,normals,rim,measured,opts)
                q = chart.copy()
                q[ids,2] = z
                fixed = rim.copy()
                fixed[pairs] = False
                np.testing.assert_equal(chart[fixed],q[fixed])
                np.testing.assert_equal(chart[:,:2],q[:,:2])
                self.assertGreater(np.diff(q[pairs,2],axis=1).min(),.00195)
                self.assertLess(np.max(abs(q[:,2]-target)),.00004)
                self.assertGreater(np.max(abs(chart[:,2]-target)),.0005)

    def test_rejects_missing_ambiguous_or_unordered_pairs(self):
        _,chart,_,_,rim,_,_ = paired(0.)
        extra = np.vstack((chart,chart[9]))
        for data,edge in ((chart,np.zeros_like(rim)),(extra,np.r_[rim,True]),
                          (chart[:2],rim),(chart*np.array([1.,1.,0.]),rim)):
            with self.assertRaises(ValueError):
                separation.twins(data,edge)
        for opts in (dict(inner=12.),dict(keep=0.),dict(minimum=-.2),dict(direction=4.)):
            with self.assertRaises(ValueError):
                separation.Options(**opts)
