"""Camera-independent checks on the subpixel repair and native front lock."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from depth.closure import close, _patch, _cells
from depth.merge import SensorPair
from depth.occlusion import Shadow
from depth.rays import View
from depth.relief import mesh
from depth.section import Portrait, Section, raster_camera


def sheet(scale=1.,perspective=False):
    height,width=27,47
    origin=[23.,13.,0.]
    r=Rotation.from_euler('y',-37,degrees=True).as_matrix()
    k=.007*scale if perspective else 0.
    a=Portrait(np.eye(3),scale,origin,origin[:2],k)
    b=Portrait(r,scale,origin,origin[:2],k)
    z=np.zeros((height,width),'f')
    first=np.ones_like(z,bool)
    first[[0,-1]]=False
    first[:,[0,-1]]=False
    v,t=mesh(z,first,a)
    q=np.float32(a.project(v))
    hit,_,d=raster_camera(b,b.project(v),t,width,height)
    second=hit>=0
    d[~second]=0.
    n=np.zeros(z.shape+(3,),'f')
    n[...,2]=1.
    m=np.float32(n@r.T)
    code=np.full(q.shape,[127,127,255],dtype='uint8')
    p=SensorPair(12./scale,q,np.uint32(t),code,View('a',a,z,first,n),View('b',b,d,second,m),
                 first,second,n,m,dict(z=d,raw=d,mask=second))
    p.section=Section(a,b)
    return p,(p.q,p.tri,code)


class ContinuousClosure(unittest.TestCase):
    def test_correct_projection_is_untouched(self):
        for perspective in [True,False]:
            for scale in [.1,1.,19.]:
                p,sol=sheet(scale,perspective)
                x,out=close(p,p.q,p.z,sol,lambda *_: self.fail('unexpected rebuild'))
                self.assertIs(x,p.q)
                self.assertIs(out,sol)

    def test_subdivision_does_not_change_the_observation(self):
        for scale in [.1,1.,19.]:
            p,sol=sheet(scale,True)
            orig=tuple(a.copy() for a in sol)
            q,t,n=_patch(p,sol,p.z,np.array([[18.15,10.48]]),plane=True)
            self.assertGreater(len(t),len(p.tri))
            for expected,actual in zip(orig,(q,t,n)):
                np.testing.assert_array_equal(expected,actual[:len(expected)])
            patch=t[len(p.tri):]
            self.assertFalse(Shadow(p.f,p.sa,p.q,p.tri).test(q,patch).any())
            # Every tested oblique point must still lie in its native sensor cell.
            uv=p.c.project(p.f.unproject(q[patch]))
            np.testing.assert_array_less(np.abs(uv[...,:2]-[18.5,10.5]),1.501)
            self.assertTrue(np.all(uv[...,2]>-p.span))
            self.assertEqual(len(np.unique(q[len(p.q):],axis=0)),len(q)-len(p.q))

    def test_boundaries_do_not_wrap_onto_the_opposite_edge(self):
        p,sol=sheet()
        self.assertEqual(_cells(p,np.array([[-1.,4.],[p.w,9.]]),0).shape,(0,3,2))
        self.assertIs(_patch(p,sol,p.z,np.empty((0,2))),sol)

