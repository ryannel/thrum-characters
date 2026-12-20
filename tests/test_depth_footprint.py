"""An untouched centre and a full 4×4 sample grid can hide a real seam."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from depth.footprint import uncovered
from depth.coverage import gaps


def split(x0, x1):
    strips=np.array([[[a,-.5,1.],[b,-.5,1.],[b,2.5,1.],[a,2.5,1.]]
                     for a,b in ((-.5,x0),(x1,2.5))],dtype='f')
    faces=np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6]],dtype='i')
    return strips.reshape(-1,3),faces


class PixelFootprints(unittest.TestCase):
    def setUp(self):
        self.mask=np.ones((3,3),bool)

    def test_local_crease_does_not_need_two_source_layers(self):
        from depth.inspection import pair
        z=np.zeros((80,96),'f')
        m=np.ones_like(z,bool)
        m[35:38,48:50]=False
        n=np.zeros(z.shape+(3,),'f')
        n[...,2]=1.
        folded=n.copy()
        folded[18:60,48,0]=.8
        folded[18:60,48,2]=.6
        r=pair(z,z,n,n,folded,m,m,m,m,180,full=False)
        self.assertEqual(len(r['focus']['normal']),0)
        self.assertGreater(r['creases']['regions']['pixels'],30)
        self.assertIn(48,[x for x,y in r['focus']['creases'][0]['markers']])
        for x,y in r['focus']['creases'][0]['markers']:
            self.assertTrue(m[y,x])
        same=pair(z,z,folded,n,folded,m,m,m,m,180,full=False)
        self.assertEqual(same['creases']['regions']['pixels'],0)
        self.assertEqual(same['focus']['creases'],[])

    def test_many_small_disjoint_faces_do_not_fragment_free_space(self):
        # The edges have thousands of intersections only when extended to
        # infinite lines. The triangles are disjoint and fit inside one pixel.
        u = np.linspace(.8, 1.4, 140)
        tri = np.float32([[[x,.6,1],[x,.7,1],[x-.001,.6,1]] for x in u] +
                         [[[.6,y,1],[.7,y,1],[.6,y+.001,1]] for y in u])
        faces = np.arange(3 * len(tri), dtype="i").reshape(-1, 3)
        expected = 1. - np.abs(np.linalg.det(np.diff(tri[:, :, :2].astype(float), axis=1))).sum()/2
        for order in (faces, faces[::-1, ::-1]):
            xy, area = uncovered(tri.reshape(-1, 3), order, self.mask)
            np.testing.assert_allclose(area, [expected], rtol=0, atol=1e-7)
            self.assertTrue(((xy > .5) & (xy < 1.5)).all())

    def test_subsample_blind_spot(self):
        points,faces=split(1.05,1.07)
        missed,inside,_=gaps(points,faces,self.mask,4)
        self.assertEqual(int(missed[inside].sum()),0)
        xy,area=uncovered(points,faces,self.mask)
        np.testing.assert_allclose(area,[.02],atol=2.e-7)
        self.assertTrue(1.05 < xy[0,0] < 1.07)
        self.assertLess(abs(xy[0,1]-1),.5)

    def test_inspector_locates_a_crack_even_when_all_samples_hit(self):
        from depth.inspection import pair
        z=np.zeros((32,48),'f')
        n=np.zeros(z.shape+(3,),'f')
        n[...,2]=1.
        m=np.ones_like(z,bool)
        inner=m.copy()
        inner[[0,-1]]=False
        inner[:,[0,-1]]=False
        field=np.zeros_like(z,dtype='uint8')
        location=np.array([[19.06,22.03]])
        area=np.array([.02])
        r=pair(z,z,n,n,n,m,m,m,m,32,subpixels=(field,inner,16),footprint=(location,area))
        self.assertEqual(r['seams']['missed'],0)
        self.assertAlmostEqual(r['seams']['openArea'],.02)
        self.assertEqual(r['focus']['gaps'][0]['markers'],[[19,22]])
        with self.assertRaises(ValueError):
            pair(z,z,n,n,n,m,m,m,m,32,subpixels=(field,inner,16),footprint=(location*0,area))

    def test_touch_overlap_and_duplicate(self):
        for a,b in [(1.025,1.025),(1.05,1.02),(.5,.5)]:
            points,faces=split(a,b)
            xy,area=uncovered(points,np.vstack((faces,faces)),self.mask,interior=False)
            self.assertEqual(len(area),0)
            self.assertEqual(xy.shape,(0,2))

    def test_partial_and_empty(self):
        pts,faces=split(.8,1.25)
        self.mask[0]=False
        xy,area=uncovered(pts,faces,self.mask,interior=False)
        self.assertEqual(len(xy),2)
        np.testing.assert_allclose(area,.45)
        xy,area=uncovered(pts,faces[:0],self.mask,interior=False)
        self.assertEqual(len(xy),6)
        np.testing.assert_array_equal(area,np.ones(6))
        with self.assertRaises(ValueError):
            uncovered(pts,faces+10,self.mask)

    def test_oblique_triangle(self):
        tri=np.array([[-.5,-.5,0],[.5,-.5,0],[-.5,.5,0]])
        f=np.int32([[2,1,0]])
        _,area=uncovered(tri,f,self.mask[:1,:1],interior=False)
        self.assertEqual(float(area[0]),.5)

