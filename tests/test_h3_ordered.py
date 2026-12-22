"""Synthetic regression tests for consecutive locked observations."""
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from dataclasses import replace
import numpy as np

HERE=Path(__file__).resolve().parents[1]
with patch.object(sys,'path',[str(HERE/'proof/83-body'),str(HERE/'pipeline'),*sys.path]):
    from sculpt.evidence import Camera,View,orbit
    from sculpt.sequence import Sequence,front_camera,on_grid
    from sculpt import paired
    from h3_ordered import guard,witness
    from h3_closed_order import chart,separated,reconcile
    from h3_dome import harmonic,posterior
    from h3_transverse import detect


def front_sheet():
    yy,xx=np.mgrid[-18:19,-18:19]/110.
    z=np.sqrt(np.maximum(.156**2-xx**2-yy**2,0.)).astype('f')
    normal=np.stack([xx,-yy,z],axis=-1)/.156
    camera=Camera(orbit(0,0),110.,[18,18,0])
    view=front_camera(View('Front',camera,z,z>0,normal,foreground=z>0))
    return view,Sequence(view,.34,rim=True).surface


class Geometry(unittest.TestCase):
    def test_contacts(self):
        # The two nearly parallel facets touch neither in 3D nor in projection.
        # Rows have a narrow gap over x, with just one common y value.
        points=np.array([[-.002680421,.85505426,.034583833],[-.0017869473,.85505426,.036088884],
                         [-.0017869473,.8541608,.036088884],[-.0008934736,.8541608,.03748362],
                         [-.002680421,.855501,.034583833],[-.0017869473,.855501,.036088884]],'f')
        tris=np.array([[1,2,3],[5,4,0]])
        self.assertEqual(detect(points,tris)[0],0)
        v=np.array([[0,0,0],[.1,0,0],[0,.1,0],[.02,.02,-.01],[.02,.02,.01],[.04,.04,.01]])
        f=np.arange(6).reshape(2,3)
        count,marked=detect(v,f)
        self.assertEqual(count,1)
        self.assertTrue(marked.all())
        self.assertEqual(detect(v,np.array([[0,1,2],[0,3,4]]))[0],1)
        v[3:,2]=0
        v[5,0]=.035
        self.assertEqual(detect(v,np.array([[0,1,2],[0,3,5]]))[0],0)

    def test_chart_order_and_noninjective_footprint(self):
        v,m=front_sheet()
        count=int(v.foreground.sum())
        self.assertEqual(chart(m,v.camera,count)['boundary'],len(m.xyz)-count)
        p=paired.join(m,v.camera,v.foreground,-v.z)
        self.assertGreater(separated(m,p,count),0.)
        points=p.xyz.copy()
        points[-1,2]=m.xyz[count-1,2]
        with self.assertRaises(ValueError):
            separated(m,replace(p,xyz=points),count)
        moved=m.xyz.copy()
        moved[1,:2]=m.xyz[0,:2]
        with self.assertRaises(ValueError):
            chart(replace(m,xyz=moved),v.camera,count)

    def test_rim_interpolation_ignores_a_front_feature(self):
        v,m=front_sheet()
        z=v.z.copy()
        z[18,18]+=.12
        a=harmonic(v.foreground,v.z,v.camera.scale)
        b=harmonic(v.foreground,z,v.camera.scale)
        np.testing.assert_array_equal(a.mid,b.mid)
        np.testing.assert_array_equal(a.radius,b.radius)
        self.assertLess(float(a.radius[18,4]),float(a.radius[18,18]))
        empty=np.zeros_like(z)
        back=posterior(a,empty,empty>0,empty)
        self.assertTrue(np.all(back[v.foreground]<v.z[v.foreground]))

    def test_preserve_depth_triangle_and_misses(self):
        v,m=front_sheet()
        o=paired.join(m,v.camera,v.foreground,-v.z)
        p=paired.join(m,v.camera,v.foreground,-v.z*.74)
        c=Camera(orbit(41,0),110.,[18,18,0.])
        sensors=[('Left',c,v.z.shape)]
        frames=[dict(name=k,camera=cam.record(),shape=v.z.shape) for k,cam in [('Front',v.camera),('Left',c)]]
        original=witness(o,frames)
        q,report=reconcile(o,p,v.camera,v.foreground,sensors)
        self.assertGreater(report['moved'],0)
        self.assertEqual(witness(q,frames),original)
        self.assertNotEqual(witness(p,frames),original)
        guard(witness(m,frames[:1]),original)
        with self.assertRaises(ValueError):
            guard(original,witness(p,frames))
        with self.assertRaises(ValueError):
            guard(witness(m,frames[:1]),witness(q,frames[:1]))
        self.assertEqual(detect(q.xyz,q.faces)[0],0)
