"""Local regularisation acts on displacement and preserves sharp data."""
from dataclasses import replace
import unittest
import numpy as np
from tests.test_surface_rim_transport import patch
from tests.test_surface_finish import barrel, plate
from motion_curvature import curvature, coherent


class TestRegularity(unittest.TestCase):
    def test_scatter_uses_only_valid_directions(self):
        normal=np.zeros((31,31,3),'f')
        mask=np.ones((31,31),bool)
        mask[:2]=False
        normal[2:,:16,2]=1.
        normal[2:,16:,0]=1.
        value=coherent(normal,mask,2.,.05)
        self.assertEqual(value[1].sum(),0.)
        self.assertGreater(value[2,2],.999)
        self.assertLess(value[20,16],.01)
        self.assertGreater(value[23,30],.999)

    def test_translation_components_and_scale(self):
        v,t=patch(13,0.)
        axis=np.tile([0.,0.,1.],(len(v),1))
        weight=np.ones(len(v),'f')
        reference=curvature(v,t,axis,weight,.6)
        np.testing.assert_allclose(reference@np.ones(len(v)),0.,atol=4.e-6)
        for size in (.01,62.5):
            H=curvature(v*size,t,axis,weight,.6*size)
            np.testing.assert_allclose(H.toarray(),reference.toarray(),atol=3.e-6)
        x=np.vstack([v,v+[0.,0.,.002]])
        F=np.vstack([t,t+len(v)])
        H=curvature(x,F,np.vstack([axis,-axis]),np.tile(weight,2),.6)
        self.assertEqual(H[:len(v),len(v):].nnz,0)

    def test_exact_input_and_bump(self):
        from variational import refine
        v, t = barrel(48,24)
        for scale in (.05, 62.5):
            x = np.float32(v*scale)
            e=plate("A",scale,0,x,t)
            delta,_=refine(x,t,[e],scale,pitch=1/121.,curvature=.015)
            self.assertLess(np.max(abs(delta)),1.e-6*scale)
            i,j=np.indices(e.z.shape)
            bump=np.exp(-((i-103.)**2+(j-103.)**2)/360.)
            moved=replace(e,z=e.z+bump*scale*.04)
            dx,_=refine(x,t,[moved],scale,pitch=1/121.,curvature=.015,depth=.7)
            use=(v[:,2]>.5)&(np.hypot(*v[:,:2].T)<.087)
            self.assertGreater(float(dx[use,2].mean())/scale,.003)

