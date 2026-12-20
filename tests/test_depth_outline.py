"""Anatomy-free projection bounds on two directions and two world scales."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy import sparse

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from depth.camera import Camera
from depth.silhouette import Outline, pairs, supported, rows


def outline(rotation=np.eye(3),*,scale=1.,radius=16):
    y,x = np.ogrid[-32:33,-32:33]
    return Outline(Camera(rotation,scale,[32.,32.,0.]),(x*x+y*y<=radius**2),erosion=1)


class OpposedMasks(unittest.TestCase):
    def setUp(self):
        self.backward = np.diag([-1.,1.,-1.])
        self.fields = {'a':outline(),'b':outline(self.backward)}
        self.vertices = np.array([[0.,0.,1.],[18.,0.,-3.],[24.,0.,67.],[-23.,0.,-8.],[44.,0.,2.]])
        self.size = len(self.vertices)
        self.conf = {k:np.ones(self.size) for k in self.fields}
        self.mass = np.ones(self.size)
        M = sparse.eye(3*self.size,format='csr')
        self.maps = tuple(M[i*self.size:(i+1)*self.size] for i in range(3))

    def test_exact_and_ambiguous_near_rim_not_forced(self):
        for _,i,normal,d in supported(self.fields,self.vertices,2.):
            np.testing.assert_array_equal(i,[2,3])
            self.assertTrue(np.all(d>2.))
            np.testing.assert_allclose(normal,[[-1.,0.,0.],[1.,0.,0.]],atol=1.e-6)
        for _,ids,*_ in supported(self.fields,self.vertices[:2],2.):
            self.assertFalse(len(ids))

    def test_single_or_duplicate_cannot_act(self):
        self.assertEqual(pairs({}),[])
        self.assertEqual(pairs({'a':outline()}),[])
        self.assertEqual(pairs({'a':outline(),'copy':outline()}),[])
        enlarged = dict(self.fields,b=outline(self.backward,radius=26))
        self.assertFalse(any(len(i) for _,i,*_ in supported(enlarged,self.vertices,2.)))

    def test_inward_step_shared_across_opposite_views(self):
        dx = np.zeros(3*self.size)
        dx[2:4] = [-1.,1.]
        terms = list(rows(self.fields,self.vertices,self.maps,self.mass,self.conf,2.,1.))
        self.assertEqual(len(terms),2)
        for J,d,w in terms:
            np.testing.assert_allclose(J@dx,[1.,1.],atol=1.e-6)
            self.assertTrue(np.all(w>0))
            self.assertLess(np.sum(w*(J@dx-d)**2),np.sum(w*d*d))

    def test_switching_units_preserves_solution(self):
        q = .001
        fields = {k:outline(v.camera.R,scale=1/q) for k,v in self.fields.items()}
        A = rows(self.fields,self.vertices,self.maps,self.mass,self.conf,2.,1.)
        B = rows(fields,q*self.vertices,self.maps,q*q*self.mass,self.conf,2*q,q)
        for (J,d,w),(K,e,v) in zip(A,B,strict=True):
            np.testing.assert_allclose(J.toarray(),K.toarray())
            np.testing.assert_allclose(q*d,e)
            np.testing.assert_allclose(q*q*w,v)

    def test_confidence_lock_and_bad_metadata(self):
        self.mass[3] = 0.
        self.conf['a'][2] = 0.
        stats = {}
        terms = list(rows(self.fields,self.vertices,self.maps,self.mass,self.conf,2.,1.,stats))
        self.assertEqual(len(terms),1)
        self.assertEqual(stats['a']['active'],0)
        self.assertEqual(stats['b']['active'],1)
        self.conf['b'][0] = np.nan
        with self.assertRaises(ValueError):
            list(rows(self.fields,self.vertices,self.maps,self.mass,self.conf,2.,1.))
        with self.assertRaises(ValueError):
            list(supported(self.fields,self.vertices,0.))


if __name__=='__main__':
    unittest.main()
